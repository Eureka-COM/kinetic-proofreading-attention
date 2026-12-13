"""Structural checks for the published, device-independent GPU trial analysis."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_gpu_trial import summarize


class TrialChecks(unittest.TestCase):
    root = Path(__file__).resolve().parents[1] / "research" / "kpa_gpu"

    def test_archived_grid(self):
        report = summarize(self.root)
        self.assertEqual(report, json.loads((self.root / "summary.json").read_text()))

    def test_invalid_inputs(self):
        for name, change in (
            ("pilot", lambda data: data.pop()),
            ("pilot", lambda data: data[0].update(shared_sha256="other")),
            ("pilot", lambda data: data[0]["time_match"].update(steps=1)),
            ("screen", lambda data: data[0]["ms"].pop()),
            ("launch", lambda data: data["e2e"].pop()),
            ("launch", lambda data: data["fixed_control"].pop()),
            ("confirm", lambda data: data[0].update(lr=.005)),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                for f in self.root.glob("*.json"):
                    data = json.loads(f.read_text())
                    if f.stem == name:
                        change(data)
                    (Path(tmp) / f.name).write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    summarize(Path(tmp))
