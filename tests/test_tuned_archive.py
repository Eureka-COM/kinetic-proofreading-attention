import json
import math
import unittest
from pathlib import Path
from statistics import mean

from scripts import summarize_kpa_transfer as fidelity
from scripts import summarize_kpa_tuned as report

ROOT = Path(__file__).resolve().parents[1]/"research/kpa_tuned"


def get(name):
    return json.loads((ROOT/f"{name}.json").read_text())


class ArchiveTests(unittest.TestCase):
    def test_grid_archive(self):
        ds = report.grid(ROOT)
        result = report.select(ds)
        self.assertEqual(result, get("selection"))
        for m in report.METHODS:
            choices = {}
            for d in ds:
                rows = [math.log(r["val"]["ppl"]) for r in d["runs"] if r["idea"] == m]
                self.assertEqual(len(rows), 2)
                choices[d["env"]["lr"]] = mean(rows)
            self.assertEqual(result["rates"][m], min(choices, key=choices.get))

    def test_transfer_archive(self):
        result = fidelity.transfer(report.grid(ROOT), get("transfer"))
        self.assertEqual(result, get("fidelity"))
        self.assertEqual(result["exploratory_kernel"], get("exploratory_kernel"))
        for r in result["trials"]:
            self.assertAlmostEqual(math.log(r["ppl"]/r["ref_ppl"]), r["nll_delta"])

    def test_clock_archive(self):
        pilots, runs, kernel = report.grid(ROOT), report.wall(ROOT), get("kernel")
        result = report.summarize(pilots, runs, kernel)
        self.assertEqual(result, get("summary"))
        extra = fidelity.supplements(pilots, runs, kernel, get("extra_kernel"), get("exploratory_kernel"))
        self.assertEqual(extra, get("additional"))
        for i, record in enumerate(runs):
            groups = {r["idea"]: r for r in record["runs"]}
            base, gate = groups[report.KPA], groups[report.GATE]
            def gap(r):
                return math.log(r["hold"]["ppl"]/gate["hold"]["ppl"])
            self.assertAlmostEqual(result["hold_nll"][report.GATE]["delta"][i], gap(base))
            for tag, r in record.pop("additional").items():
                self.assertAlmostEqual(extra[tag]["hold_nll"][report.GATE]["delta"][i], gap(r))
                self.assertAlmostEqual(extra[tag]["speedup"]["values"][i],
                                       (r["steps"]/r["sec"])/(base["steps"]/base["sec"]))
        self.assertEqual(result, report.summarize(pilots, runs, kernel))
        runs[0]["runs"][0]["sec"] = 1499
        with self.assertRaises(ValueError):
            report.summarize(pilots, runs, kernel)

    def test_equal_archive(self):
        from scripts import summarize_kpa_equal as equal
        pilots, runs = report.grid(ROOT), report.wall(ROOT)
        records = equal.equal(ROOT)
        def summarize():
            return equal.summarize(pilots, runs, get("kernel"), records)
        result = summarize()
        self.assertEqual(result, get("equal"))
        for i, d in enumerate(records):
            scores = {r["idea"]: r["hold"]["ppl"] for r in d["runs"]}
            for m in (report.GATE, report.BASE):
                self.assertAlmostEqual(result["hold_nll"][m]["delta"][i],
                                       math.log(scores[report.KPA]/scores[m]))
        row = records[0]["runs"][0]
        for key, value in (("tokens", 100), ("rng_end", "0"*64), ("lr", 0.), ("seed", -1)):
            original = row[key]
            row[key] = value
            with self.assertRaises(ValueError):
                summarize()
            row[key] = original

    def test_rate_sensitivity(self):
        from scripts import summarize_kpa_equal as equal
        shared = equal.equal(ROOT, "common")
        def check():
            return equal.summarize(report.grid(ROOT), report.wall(ROOT), get("kernel"), equal.equal(ROOT), shared)
        out = check()
        self.assertEqual(out, get("sensitivity"))
        for split in ("hold", "val"):
            shifts = out[split]["selected_minus_common"]
            for i, d in enumerate(out[split]["gap_shift"]["delta"]):
                self.assertAlmostEqual(d, shifts[report.KPA]["delta"][i]-shifts[report.GATE]["delta"][i])
        shared[1]["runs"][0]["rng_end"] = "b"*64
        with self.assertRaises(ValueError):
            check()

    def test_interpolation_limits(self):
        from scripts.kpa_timed_targets import between, targets
        a = dict(tokens=100, hold=dict(loss=3.))
        b = dict(tokens=400, hold=dict(loss=2.))
        self.assertEqual(between(a, b, 2.5), {"linear": 250., "log": 200.})
        for goal in (1.99, 3.01):
            self.assertIsNone(between(a, b, goal))
        result = targets(ROOT)
        self.assertEqual(result, get("targets"))
        self.assertIsNone(result[report.GATE]["mean"])

    def test_interpolation_sensitivity(self):
        from scripts.kpa_timed_targets import sensitivity
        def at(n, loss):
            return dict(tokens=n, hold=dict(loss=loss))
        a, b = at(100, 5.), at(300, 3.)
        d = sensitivity(a, b, dict(packed=at(125, 4.75), combined=at(150, 4.)), 4.5)
        self.assertEqual(d["via_combined"]["speedup"]["linear"], 1.25)
        self.assertEqual(d["residuals"]["combined"]["linear"], -.5)
        self.assertEqual(d["residuals"]["packed"]["linear"], 0.)
