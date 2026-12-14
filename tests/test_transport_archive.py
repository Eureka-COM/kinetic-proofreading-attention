import copy
import json
import math
from pathlib import Path
from statistics import mean
import unittest

from scripts import summarize_kpa_context as long
from scripts import summarize_kpa_transport as short
from scripts.plot_kpa_transport import render

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_transport"


def get(stem):
    return json.loads((ROOT/f"{stem}.json").read_text())


class TransportArchiveTests(unittest.TestCase):
    def test_tables_and_figure(self):
        self.assertEqual(short.load(ROOT), get("summary"))
        self.assertEqual(long.load(ROOT), get("context_summary"))
        self.assertEqual(render(ROOT), (ROOT/"comparison.html").read_text())

    def test_contrasts_from_span_ppl(self):
        short_table = short.load(ROOT)
        long_table = long.load(ROOT)
        for i, seed in enumerate(short.SEEDS):
            a = {r["mode"]: r for r in get(f"transport{seed}")["runs"]}
            b = {r["mode"]: r for r in get(f"context{seed}")["runs"]}

            def diff(left, right):
                return mean(math.log(x["ppl"]/y["ppl"]) for x, y in zip(left, right))

            for tag, row in short_table["transport_minus"].items():
                self.assertAlmostEqual(diff(a["transport"]["holds"], a[tag]["holds"]), row["hold"]["delta"][i])
            for tag, row in long_table["methods"].items():
                self.assertAlmostEqual(diff(b[tag]["holds"], b[tag]["reset"]), row["long_minus_reset"]["delta"][i])
            self.assertAlmostEqual(diff(a["transport"]["holds"], b["prior"]["holds"]),
                                   long_table["transport_minus_prior"]["delta"][i])
            self.assertAlmostEqual(diff(b["linear"]["holds"], b["linear_prior"]["holds"]),
                                   long_table["linear_minus_prior"]["delta"][i])

    def test_unpaired_or_incomplete(self):
        seed = short.SEEDS[0]
        a, b = get(f"transport{seed}"), get(f"context{seed}")
        for mutate in (lambda d: d["runs"].reverse(), lambda d: d["runs"][1].update(rng="f"*64),
                       lambda d: d["runs"][1]["holds"].pop(), lambda d: d["env"]["spans"].reverse(),
                       lambda d: d["runs"][2].update(lr=.002)):
            for data, validate, arg in ((a, short.validate, a["env"]["kernel"]), (b, long.validate, a)):
                bad = copy.deepcopy(data)
                mutate(bad)
                with self.assertRaises(ValueError):
                    validate(bad, seed, arg)
        b["runs"][0]["holds"][0]["quarter"][0] += .01
        with self.assertRaises(ValueError):
            long.validate(b, seed, a)
        raw = get("fla")
        raw["rows"][0]["median"]["linear"] *= .9
        with self.assertRaises(ValueError):
            short.validate_fla(raw)

    def test_adjacent_and_blocks(self):
        from statistics import median
        raw = get("adjacent")
        self.assertEqual(set(raw["checks"]), {"32", "64", "128"})
        for errors in raw["checks"].values():
            self.assertEqual(len(errors), 6)
            self.assertTrue(all(0 <= x < .02 for x in errors))
        self.assertEqual([r["t"] for r in raw["rows"]], [512, 2048, 8192, 32768])
        for r in raw["rows"]:
            for mode, values in r["ms"].items():
                self.assertEqual(len(values), 2*len(r["ms"]))
                self.assertTrue(all(0 < x < math.inf for x in values))
                self.assertEqual(median(values), r["median"][mode])
        blocks = get("blocks")
        self.assertEqual(len(blocks["rows"]), 6)
        for r in blocks["rows"]:
            self.assertEqual(r["params"], 110924)
            self.assertEqual(len(r["variants"]), 6)
            t, w = r["t"], r["width"]
            for v in r["variants"]:
                n = sum((i % w)+1+w*min(v["keep"], i//w)+v["compress"]*(i//w) for i in range(t))
                self.assertAlmostEqual(v["logical_fraction"], 2*n/(t*(t+1)))
                self.assertTrue(0 < v["bpb"] < 8)
