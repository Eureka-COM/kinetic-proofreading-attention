import copy
import hashlib
import json
import math
from statistics import mean
import unittest

import numpy as np

from scripts import summarize_kpa_bias as study


class BiasArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.prior = study.load()

    def test_samplers(self):
        for d, seed in zip(self.raw, study.SEEDS):
            env = d["env"]
            sections = []
            start = 0
            for a, b in sorted(env["spans"]+env.get("extra_spans", [])):
                sections.append((start, a-4096))
                start = b+4096
            sections.append((start, 117121417))
            n = sum(b-a-8192 for a, b in sections)
            self.assertEqual(n, env["long_starts"])
            rng = np.random.default_rng(20_000_000+seed)
            positions = []
            for index in rng.integers(n, size=2):
                for a, b in sections:
                    if index < b-a-8192:
                        positions.append(int(a+index))
                        break
                    index -= b-a-8192
            calibrated = next(r for r in d["runs"] if r["mode"] == "calibrated")
            self.assertEqual(calibrated["calibration"]["starts"], positions)
            rng = np.random.default_rng(seed*100+1)
            for i in range(1, 2501):
                rng.integers(n, size=2)
                if i in (560, 640, 2500):
                    state = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
                    for r in d["runs"]:
                        key = {560: r["branch_rng"], 640: r["equal"]["rng"], 2500: r["rng"]}[i]
                        self.assertEqual(key, hashlib.sha256(state).hexdigest())

    def test_contrasts(self):
        result = study.summarize(self.raw, self.prior)
        self.assertEqual(result, json.loads((study.ROOT/"summary.json").read_text()))
        for i, (r, old) in enumerate(zip(self.raw, self.prior)):
            x, y = [next(k for k in data["runs"] if k["mode"] == "calibrated") for data in (r, old)]
            gap = np.max(np.abs(np.array(x["local_bias"])-np.array(y["local_bias"])))
            self.assertAlmostEqual(gap, result["repeat_bias_gap"][i])
            for key in ("short", "long"):
                a, b = [v["equal"] if key == "short" else v for v in (x, y)]
                delta = mean(math.log(u["ppl"]/v["ppl"]) for u, v in zip(a["holds"], b["holds"]))
                self.assertAlmostEqual(delta, result["reruns"]["calibrated"][key]["delta"][i])
        for i, d in enumerate(self.raw):
            by = {r["mode"]: r for r in d["runs"]}
            for pair, stats in result["pairs"].items():
                a, b = [by[m] for m in pair.split("-")]
                self.assertAlmostEqual(stats["speed"]["values"][i], b["sec"]/a["sec"])
                for key in ["short", "long"]+(["extra"] if i >= 3 else []):
                    field = "extra" if key == "extra" else "holds"
                    left, right = [(r["equal"] if key == "short" else r)[field] for r in (a, b)]
                    diff = mean(math.log(u["ppl"]/v["ppl"]) for u, v in zip(left, right))
                    self.assertAlmostEqual(stats[key]["delta"][i-3 if key == "extra" else i], diff)
            def score(m):
                return mean(math.log(v["ppl"]) for v in by[m]["holds"])
            interaction = score("shared_low")-score("zero_low")-score("shared")+score("zero")
            self.assertAlmostEqual(interaction, result["interaction"]["long"]["delta"][i])

    def test_decisions(self):
        result = study.summarize(self.raw, self.prior)
        pairs = result["pairs"]
        gate = pairs["shared-calibrated"]
        decisions = result["decisions"]
        self.assertEqual(decisions["advance_shared"], abs(mean(gate["long"]["delta"])) <= .01
                         and mean(gate["extra"]["delta"]) <= .01)
        self.assertEqual(decisions["low_rate_competitive"],
                         mean(pairs["zero_low-calibrated"]["long"]["delta"]) <= .01)
        ds = [pairs["kinetic-"+m]["long"]["delta"] for m in ("shared", "calibrated")]
        self.assertEqual(decisions["kinetic_lead"], all(mean(d) <= -.01 and sorted(d)[4] < 0 for d in ds))

    def test_rejects_corruption(self):
        for mutate in (lambda d: d["runs"].reverse(), lambda d: d["env"].pop("extra_spans"),
                       lambda d: d["env"].update(source_sha256="0"*64),
                       lambda d: d["runs"][0].update(model_sha256="0"*64),
                       lambda d: d["runs"][0]["extra"].pop(),
                       lambda d: d["runs"][0]["history"][-1].__setitem__(3, .001),
                       lambda d: d["runs"][0]["local_bias"][0].__setitem__(1, 0.),
                       lambda d: d["runs"][0].update(calibration={})):
            bad = copy.deepcopy(self.raw[3])
            mutate(bad)
            with self.assertRaises(ValueError):
                study.validate(bad, study.SEEDS[3])
