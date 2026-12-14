"""A CPU falsification probe for update routing and delta-state interference."""
import json
import math
from statistics import mean

import numpy as np

SIZES = (32, 128, 512)
SEEDS = (1289, 2243, 3671, 4799, 6029, 7753)
SIMPLE = ("dot", "minimum", "soft_min")
KPA = ("flux", "cyclic_flux")
LENGTH = 2048


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def addresses(n, rng):
    # One variable field per group. The remaining fields collide deliberately.
    keys = rng.normal(size=(n//8, 4, 16)).repeat(8, 0)
    variable = np.arange(n)//8 % 4
    keys[np.arange(n), variable] = rng.normal(size=(n, 16))
    return 4*unit(keys), variable


def stream(n, seed, unreliable):
    rng = np.random.default_rng([seed, n])
    keys, variable = addresses(n, rng)
    ids = rng.integers(n, size=LENGTH)
    perm = rng.permutation(LENGTH)
    valid = np.zeros(LENGTH, bool)
    valid[perm[:LENGTH//2]] = True
    q = keys[ids].copy()
    fields = rng.integers(4, size=LENGTH)
    bad = ~valid
    if unreliable:
        # Only a common (not distinguishing) field is corrupted on positives.
        corrupt = perm[:LENGTH//8]
        fields[corrupt] = (variable[ids[corrupt]]+1+fields[corrupt] % 3) % 4
        bad[corrupt] = True
    replacements = 4*unit(rng.normal(size=(LENGTH, 16)))
    q[bad, fields[bad]] = replacements[bad]
    q = 4*unit(q+rng.normal(scale=.55, size=q.shape))
    return keys, q, ids, valid


def scores(sim):
    """Field cosines for norm-four vectors, with the original initial KPA rates."""
    scaled = 4*sim
    bind = np.logaddexp(0., scaled)
    on = bind+1e-4
    total = on+np.logaddexp(0., -1.)+.001+math.log(2)*np.maximum(0., 2.-2.*sim)
    log_s = np.log(on/total)
    # Ranking by log flux has the same order as the unnormalized numerator.
    first = np.log(bind[..., 0])+log_s[..., 1:].sum(-1)
    symmetric = np.log(bind).mean(-1)+.75*log_s.sum(-1)
    return dict(dot=sim.mean(-1), minimum=sim.min(-1),
                soft_min=-np.logaddexp.reduce(-10*sim, axis=-1)/10,
                flux=first, cyclic_flux=symmetric)


def routes(keys, q):
    dot = q.reshape(len(q), -1) @ keys.reshape(len(keys), -1).T
    cols = np.argpartition(-dot, 3, axis=1)[:, :4]
    sim = (q[:, None]*keys[cols]).sum(-1)/16
    rows = np.arange(len(q))
    winners = {}
    for name, values in scores(sim).items():
        ix = values.argmax(-1)
        winners[name] = (cols[rows, ix], values[rows, ix])
    return cols, winners


def fit(n):
    keys, q, ids, valid = stream(n, 9901, False)
    _, choices = routes(keys, q)
    need = math.ceil(.95*valid.sum())
    limits = {}
    for name, (pred, score) in choices.items():
        pos = score[valid & (pred == ids)]
        limits[name] = float(np.sort(pos)[-need]) if len(pos) >= need else None
    return limits


def latest(n, addresses, keep):
    # The event index is a unique version tag, even for repeated payloads.
    out = np.full(n, -1)
    np.maximum.at(out, addresses[keep], np.flatnonzero(keep))
    return out


def delta(keys, ids, valid, values, codes):
    state = np.zeros((64, 64))
    for k, v in zip(keys[ids[valid]], codes[values[valid]]):
        state += np.outer(k, v-k @ state)
    last = latest(len(keys), ids, valid)
    active = last >= 0
    pred = (keys[active] @ state @ codes.T).argmax(1)
    return float(np.mean(pred == values[last[active]]))


def trial(n, seed, limits, unreliable):
    keys, q, ids, valid = stream(n, seed, unreliable)
    cols, choices = routes(keys, q)
    target = latest(n, ids, valid)
    active = target >= 0
    row = dict(seed=seed, shortlist=float(np.any(cols[valid] == ids[valid, None], 1).mean()),
               touched=int(active.sum()), rules={})
    for name, (pred, score) in choices.items():
        accept = score >= limits[name] if limits[name] is not None else np.ones_like(valid)
        last = latest(n, pred, accept)
        row["rules"][name] = dict(
            correct=float((accept & (pred == ids))[valid].mean()),
            spurious=float(accept[~valid].mean()),
            misroute=float((accept & (pred != ids))[valid].mean()),
            latest=float((last[active] == target[active]).mean()))
    if not unreliable:
        rng = np.random.default_rng([seed, n, 1])
        values = rng.integers(256, size=LENGTH)
        codes = unit(rng.normal(size=(256, 64)))
        row["delta"] = {k: delta(unit(x), ids, valid, values, codes) for k, x in
                        (("grouped", keys.reshape(n, 64)), ("independent", rng.normal(size=(n, 64))))}
    return row


def summarize(rows):
    def average(fn):
        return mean(fn(r) for r in rows)
    rules = {m: {k: average(lambda r: r["rules"][m][k]) for k in rows[0]["rules"][m]}
             for m in SIMPLE+KPA}
    passes = {m: rules[m]["spurious"] <= .5*min(rules[s]["spurious"] for s in SIMPLE)
              and rules[m]["correct"] >= rules["dot"]["correct"]-.02
              and rules[m]["latest"] >= max(rules[s]["latest"] for s in SIMPLE)+.05 for m in KPA}
    stats = dict(rules=rules, meets_threshold=passes, shortlist=average(lambda r: r["shortlist"]))
    if "delta" in rows[0]:
        stats["delta"] = {k: average(lambda r: r["delta"][k]) for k in rows[0]["delta"]}
    return stats


def run():
    data = {}
    for n in SIZES:
        limits = fit(n)
        record = dict(limits=limits)
        for regime in ("clean", "unreliable"):
            rows = [trial(n, s, limits, regime == "unreliable") for s in SEEDS]
            record[regime] = dict(rows=rows, summary=summarize(rows))
        data[str(n)] = record
    advance = {m: all(data[str(n)][case]["summary"]["meets_threshold"][m]
                      for n in (128, 512) for case in ("clean", "unreliable")) for m in KPA}
    return dict(events=LENGTH, seeds=list(SEEDS), sizes=data, advance=advance)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
