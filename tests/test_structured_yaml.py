import unittest
from pathlib import Path

from engineering.ecmc_structured_yaml import scalar_rows, replace_scalar
from engineering.ecmc_project_backend import _validate_ecb_yaml


class StructuredYamlTests(unittest.TestCase):
    def test_preserve_source(self):
        source = 'drive:\n  numerator: ${SCALE=1} # keep\n  denominator: 10\n'
        row = scalar_rows(source)[1]
        self.assertEqual(replace_scalar(source, row, '20'),
                         source.replace('denominator: 10', 'denominator: 20'))

    def test_comment_and_complex_values(self):
        source = 'axis:\n  name: "x # y" # comment\n  list: [1, 2]\n  block: |\n    fake: 123\n'
        self.assertEqual([(r.path, r.value) for r in scalar_rows(source)],
                         [('axis.name', '"x # y"')])

    def test_duplicate_scalar_not_editable(self):
        self.assertEqual(scalar_rows('a: 1\na: 2\n'), [])

    def test_reject_multiline_and_stale(self):
        row = scalar_rows('a: 1\n')[0]
        with self.assertRaises(ValueError):
            replace_scalar('a: 1\n', row, '2\nb: 3')
        with self.assertRaises(ValueError):
            replace_scalar('a: 3\n', row, '4')

    def test_motion_checks(self):
        schema = {"grandSchema": {"axis": {"default": {"required": "", "optional": "motion"}}},
                  "motion": {"schema": {k: {"type": "float"} for k in
                    ("drive.denominator", "encoder.denominator", "softlimits.backward", "softlimits.forward")}}}
        source = 'drive:\n  denominator: 0\nencoder:\n  denominator: ${ENC}\nsoftlimits:\n  backward: 2\n  forward: 1\n'
        issues = _validate_ecb_yaml(Path('axis.yaml'), source, 'axis', schema)
        self.assertEqual([i.line for i in issues], [2, 6])
        self.assertIn('undefined', issues[0].message)
        self.assertIn('ordering', issues[1].message)
