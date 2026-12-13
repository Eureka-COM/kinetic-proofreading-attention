import copy
import json
import unittest
from pathlib import Path

from scripts.summarize_kpa_local import summarize


class LocalStudyTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "research" / "kpa_local"
        self.data = json.loads((root/"local.json").read_text())
        self.fusion = json.loads((root/"fusion.json").read_text())
        self.summary = json.loads((root/"summary.json").read_text())
        self.gate = json.loads((root/"gate.json").read_text()) if (root/"gate.json").exists() else None

    def test_archive(self):
        result = summarize(self.data, self.fusion, self.gate)
        self.assertEqual(self.summary, result)
        self.assertEqual(len(result["small"]), 7)
        self.assertEqual(len(result["final"]), 3)

    def test_reject_corruption(self):
        for corrupt in (lambda d: d["speed"].pop(),
                        lambda d: d["final"][0].update(sec=201),
                        lambda d: d["small"][0].update(shared_sha256="wrong"),
                        lambda d: d.update(winner="BASELINE"),
                        lambda d: d["parity"].pop("self_torch.float32")):
            data = copy.deepcopy(self.data)
            corrupt(data)
            with self.assertRaises(ValueError):
                summarize(data, self.fusion, self.gate)
        with self.assertRaises(ValueError):
            summarize(self.data, self.fusion[:-1], self.gate)
