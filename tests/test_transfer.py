import copy
import math
import unittest

from scripts import summarize_kpa_transfer as fidelity
from scripts import summarize_kpa_tuned as report
from tests.test_tuned import fixture


def main_records(grid):
    rates = report.select(grid)["rates"]
    finals = []
    for i, seed in enumerate(report.FINAL):
        env = dict(grid[0]["env"], seconds=1500, kernel={}, rates=rates, seed=seed,
                   hold_sha256=report.HOLD_HASH, additional={"packed": {"direct": True}})
        rows = []
        for idea in report.order(2*i):
            r = next(copy.deepcopy(x) for x in grid[0]["runs"] if x["idea"] == idea)
            ctx = {m: dict(n=65536, quarter_nll=[3.]*4, tail_nll=[3.]*128)
                   for m in ("reset", "plain", "window", "first", "fade", "den", "both")}
            if idea not in (report.KPA, report.FULL):
                del ctx["den"], ctx["both"]
            r.update(seed=seed, lr=rates[idea], shared_sha256=str(i+2)*64, sec=1500.1,
                     budget=1500, tok_s=r["tokens"]/1500.1, context=ctx,
                     history=[[j, j*.6, 4.] for j in range(200, 2500, 200)]+[[2500, 1500.1, 4.]],
                     hold=dict(loss=3., ppl=math.exp(3.), tokens=262144))
            rows.append(r)
        extra = dict(copy.deepcopy(next(x for x in rows if x["idea"] == report.KPA)),
                     kernel=env["additional"]["packed"])
        finals.append(dict(env=env, runs=rows, additional={"packed": extra}))
    return finals


class TransferTests(unittest.TestCase):
    def test_transfer(self):
        pilots = fixture()
        env = dict(pilots[0]["env"], rates=list(report.RATES))
        rows = []
        for p in pilots:
            for r in p["runs"]:
                if r["idea"] == report.KPA:
                    for tag in (["combined", "packed"] if r["lr"] == .001 else ["combined"]):
                        rows.append(dict(copy.deepcopy(r), tag=tag, kernel=fidelity.CONFIGS[tag]))
        extra = dict(env=env, runs=rows)
        self.assertIsNotNone(fidelity.transfer(pilots, extra)["exploratory_kernel"])
        for loss in (.04, .02):
            bad = copy.deepcopy(extra)
            for r in bad["runs"]:
                r["val"]["loss"] += loss
                r["val"]["ppl"] = math.exp(r["val"]["loss"])
                if loss == .04:
                    break
            self.assertIsNone(fidelity.transfer(pilots, bad)["exploratory_kernel"])
        rows[0].update(tokens=1)
        with self.assertRaises(ValueError):
            fidelity.transfer(pilots, extra)

    def test_timed_arms(self):
        grid = fixture()
        finals = main_records(grid)
        primary = report.summarize(grid, finals, {})
        self.assertFalse(primary["beats_gate"] or primary["trails_gate"])
        def extras(ds):
            return fidelity.supplements(grid, ds, {}, {"direct": True}, None)
        self.assertEqual(extras(finals)["packed"]["speedup"]["mean"], 1.)
        for change in (lambda r: r["history"].pop(), lambda r: r.update(sec=1510),
                       lambda r: r["context"]["plain"]["tail_nll"].pop(),
                       lambda r: r["context"]["den"]["quarter_nll"].__setitem__(0, 4.),
                       lambda r: r.update(test={})):
            bad = copy.deepcopy(finals)
            change(bad[0]["runs"][0])
            with self.assertRaises(ValueError):
                report.summarize(grid, bad, {})
            bad = copy.deepcopy(finals)
            change(bad[1]["additional"]["packed"])
            with self.assertRaises(ValueError):
                extras(bad)
