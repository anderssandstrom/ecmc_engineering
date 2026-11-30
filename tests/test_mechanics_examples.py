"""Validate shipped mechanical examples against the pinned runtime schema."""
import unittest
from pathlib import Path
from engineering.ecmc_simulation_qt import mechanical_command


class MechanicalExampleTests(unittest.TestCase):
    def test_examples(self):
        root = Path(__file__).resolve().parents[1]
        examples = root / "examples" / "mechanics"
        for name, settings in (("linear-el7041.json", None),
                               ("rotary-el7062.json", examples / "rotary-el7062-native.json")):
            with self.subTest(name=name):
                args = mechanical_command(root, examples / name, settings)
                self.assertIn("--mechanics", args)
                self.assertIn("SIMIOC:SIM:", args)
                self.assertEqual("--settings" in args, settings is not None)
