"""Check the additional paper tables against the archived observations, CPU only."""
import json
import math
from pathlib import Path
import statistics as stats
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT/"paper/paper_kpa_revision.tex").read_text()


def read(name):
    return json.loads((ROOT/"research"/(name+".json")).read_text())


class RevisionTests(unittest.TestCase):
    def test_token_budget(self):
        data = read("kpa_tuned/softmax")
        for name, methods in [
            ("Dot-product Softmax", ("soft_low", "soft", None)),
            ("KPA", (None, "kpa_common", "kpa")),
            ("Headwise gated Softmax", ("gate", "gate_common", None)),
        ]:
            means = [f"{stats.mean(data['hold']['ppl'][m]['values']):.3f}" if m else "---" for m in methods]
            chosen = min(filter(None, methods), key=lambda m: stats.mean(
                math.log(x) for x in data["val"]["ppl"][m]["values"]))
            scores = data["hold"]["ppl"][chosen]["values"]
            self.assertIn(" & ".join([name, *means, f"${stats.mean(scores):.3f}\\pm{stats.stdev(scores):.3f}$"]), TEX)
        for key in ("soft_low", "gate"):
            a, b = (data["hold"]["ppl"][k]["values"] for k in ("kpa_common", key))
            for x, y in zip(a, b, strict=True):
                self.assertIn(f"{math.log(x/y):+.4f}", TEX)

    def test_timed_and_local(self):
        names = {"KPA-1.0": "KPA", "KPA-1.5": "KPA", "BASELINE": "Dot-product Softmax",
                 "ABL-104-GATE": "Headwise gated Softmax"}
        for n, f in [(8, "summary"), (32, "batch_summary")]:
            data = read("kpa_balanced/"+f)["methods"]
            for key, m in data.items():
                p = m["hold"]["values"]
                tokens = stats.mean(m["tokens"]["values"])/1e6
                self.assertIn(f"{n} & {names[key]} & {m['lr']:.4f} & {tokens:.2f} & "
                              f"${stats.mean(p):.3f}\\pm{stats.stdev(p):.3f}$", TEX)
            self.assertIn(f"{data['KPA-1.0']['nll']['mean']-data['BASELINE']['nll']['mean']:+.4f}", TEX)
        d = read("kpa_bias/low_summary")["methods"]
        for stage in ("short", "long"):
            a, b = (d[m][stage]["ppl"]["values"] for m in ("kinetic", "zero_low"))
            self.assertEqual(len(a), 6)
            self.assertTrue(all((x < y) == (stage == "short") for x, y in zip(a, b, strict=True)))
            self.assertIn(f"{stats.mean(a):.2f} versus {stats.mean(b):.2f}", TEX)

    def test_separation(self):
        d = read("kpa_contrast/results")
        p = d["primary"]
        for row in [p, next(r for r in d["rows"] if r["rotated"] and all(
                r[k] == p[k] for k in ("contrast", "shift", "noise")))]:
            for m in ["dot", "kpa"]:
                self.assertIn(f"{100*row['summary'][m]['preference']:.2f}\\%", TEX)
        self.assertEqual(p["summary"]["minimum"]["preference"], 1)
        share = d["exact"]["kpa"]["share"]
        self.assertIn(f"{100*share:.2f}\\%", TEX)
        self.assertIn(f"{share/(1-share):.2f}", TEX)

    def test_cpu_read(self):
        results = read("kpa_views/results")
        bench = read("kpa_views/bench")["results"]
        for m in ("dot", "kpa", "power", "screen_dot_int8", "screen_min_int8",
                  "screen_power", "screen_power_int8"):
            cells = []
            for group in ("digits", "har"):
                n = results[group]["results"][m.removesuffix("_int8")]["correct"]
                self.assertEqual(n, bench[group]["stats"][m]["correct"])
                us = stats.median(bench[group]["timing"][m]["wall"])
                cells.extend([f"{n:,}", f"{us:.2f}"])
            self.assertIn(" & ".join(cells), TEX)
        reps = read("kpa_views/repeat")["digits"]
        self.assertEqual(len(reps), 20)
        for m in ("screen_power", "dot", "screen_dot"):
            self.assertIn(f"{stats.mean(r['correct'][m] for r in reps)/6:.2f}\\%", TEX)
        for r in reps:
            diff = r["correct"]["screen_power"]-r["correct"]["dot"]
            ratio = stats.median(r["wall_us"]["screen_power"])/stats.median(r["wall_us"]["dot"])
            self.assertFalse(diff >= 6 and ratio <= .80)

    def test_planned_trial_and_replication(self):
        # Compare the manuscript directly with the per-seed logs, including
        # the earlier, slower implementation and the primary gated control.
        original = [{r["idea"]: r for r in read(f"kpa_tuned/wall{s}")["runs"]}
                    for s in (859, 3371, 7187)]
        for method in ("KPA-MATCHED", "BASELINE", "ABL-104-GATE", "GATE-CAL", "KPA-FULL-ROPE"):
            rows = [d[method] for d in original]
            self.assertIn(f"{stats.mean(r['hold']['ppl'] for r in rows):.3f}", TEX)
            if method in ("KPA-MATCHED", "BASELINE", "ABL-104-GATE"):
                self.assertIn(f"{stats.mean(r['tokens'] for r in rows)/1e6:.2f}M", TEX)
            if method in ("BASELINE", "ABL-104-GATE"):
                delta = [d["KPA-MATCHED"]["hold"]["loss"]-d[method]["hold"]["loss"]
                         for d in original]
                self.assertGreater(min(delta), 0)
                self.assertIn(f"{stats.mean(delta):+.4f}", TEX)
        for tag in ("KPA-1.0", "KPA-1.5"):
            pairs = []
            for seed in (2713, 5087, 7351, 9341):
                runs = {r["tag"]: r for r in read(f"kpa_balanced/balanced{seed}")["runs"]}
                left, right = runs[tag]["holds"], runs["ABL-104-GATE"]["holds"]
                pairs.append([a["loss"]-b["loss"] for a, b in zip(left, right, strict=True)])
            self.assertTrue(all(len(row) == 16 and stats.mean(row) > 0 for row in pairs))
            self.assertTrue(all(stats.mean(span) > 0 for span in zip(*pairs, strict=True)))
            self.assertIn(f"{stats.mean(map(stats.mean, pairs)):+.4f}", TEX)

    def test_separate_cooling_and_calibration(self):
        common = []
        for seed in (317, 1543, 4517):
            for stem in ("rates", "long"):
                runs = {r["idea"]: r["endpoints"] for r in read(f"kpa_long/{stem}{seed}")["runs"]}
                delta = [a["hold"]["loss"]-b["hold"]["loss"] for a, b in
                         zip(runs["KPA-MATCHED"], runs["ABL-104-GATE"], strict=True)]
                if stem == "rates":
                    self.assertEqual([v < 0 for v in delta], [True, False, False])
                else:
                    common.append(delta[-1])
        self.assertLess(stats.mean(common), 0)
        endpoints = [[], []]
        for seed in (1987, 4271, 8179, 3059, 6217, 10513):
            r = next(r for r in read(f"kpa_bias/low{seed}")["runs"] if r["mode"] == "calibrated")
            for values, stage in zip(endpoints, (r["equal"], r), strict=True):
                values.append(math.exp(stats.mean(span["loss"] for span in stage["holds"])))
        self.assertIn(" and ".join(f"{stats.mean(values):.2f}" for values in endpoints), TEX)

    def test_row_mass_range(self):
        def stage(c):
            on = math.log1p(math.exp(4*c)) + .0001
            total = on + math.log1p(math.exp(-1)) + .001 + 2*math.log(2)*(1-c)
            return on/total, total

        def flux_load(cosines):
            flux, load = math.log1p(math.exp(1)), 0
            for c in cosines:
                eta, total = stage(c)
                flux *= eta
                load += flux/total
            return flux, load

        a, la = flux_load([.25]*3)
        masses = []
        for x, y in ((.9, -.4), (-.4, .9)):
            b, lb = flux_load([x, y, .25])
            masses.append((a+b)/(1+la+lb))
        self.assertIn(f"from {min(masses):.3f} to {max(masses):.3f}, averaging {stats.mean(masses):.3f}", TEX)
