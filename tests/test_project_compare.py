"""Read-only comparison regression tests, without Qt or IOC connections."""
import unittest
from types import SimpleNamespace
from pathlib import Path
from engineering.ecmc_project_compare import compare_inventory


def obj(kind, **details):
    return SimpleNamespace(kind=kind, details=list(details.items()),
                           title=kind, source=Path("startup.cmd"), line=7)


class ComparisonTests(unittest.TestCase):
    def test_matching_and_differing_objects(self):
        project = [
            obj("slave", SLAVE_ID="00", HW_DESC="EL7062_OPT"),
            obj("slave", SLAVE_ID="1", HW_DESC="EL1008"),
            obj("axis", AXIS_ID="2", AX_NAME="X"),
            obj("axis", AXIS_ID="3", AX_NAME="Y"),
            obj("plc", PLC_ID="4"),
            obj("master_slave_sm", SM_ID="5"),
        ]
        runtime = {"hardware": [{"id": "0", "name": "EL7062"}, {"id": "1", "name": "EL2008"}],
                   "axes": [{"id": "2", "name": "X"}, {"id": "3", "name": "Z"}],
                   "plcs": [{"id": "4", "name": "PLC 4"}],
                   "state_machines": [{"id": "5", "name": "State Machine 5"}]}
        results = {r.identifier: r.status for r in compare_inventory(project, runtime)}
        self.assertEqual(results, {"0": "Type consistent (not verified)", "1": "Check hardware type",
                         "2": "ID and name match", "3": "Check axis name",
                         "4": "ID match only", "5": "ID match only"})

    def test_missing_and_unknown_are_not_confirmed_mismatches(self):
        project = [obj("axis", AXIS_ID="1"), obj("axis", AXIS_ID="${AXIS}"),
                   obj("slave", HW_DESC="EL1008"), obj("plc", PLC_ID="2")]
        runtime = {"axes": [{"id": "9", "name": "Axis 9"}]}
        rows = compare_inventory(project, runtime)
        statuses = [row.status for row in rows]
        self.assertEqual(statuses.count("Unresolved / implicit ID"), 2)
        self.assertIn("Not discovered", statuses)
        self.assertIn("Not matched in project", statuses)
        self.assertIn("Inventory unavailable", statuses)

    def test_duplicate_ids_are_ambiguous(self):
        project = [obj("axis", AXIS_ID="1"), obj("axis", AXIS_ID="01")]
        rows = compare_inventory(project, {"axes": [{"id": "1", "name": "Axis 1"}]})
        self.assertEqual([row.status for row in rows], ["Ambiguous ID", "Ambiguous ID"])

    def test_fallback_runtime_name_and_unresolved_project_name(self):
        rows = compare_inventory(
            [obj("axis", AXIS_ID="1", AX_NAME="X"), obj("axis", AXIS_ID="2", AX_NAME="${NAME}")],
            {"axes": [{"id": "1", "name": "Axis 1"}, {"id": "2", "name": "Y"}]})
        self.assertEqual([row.status for row in rows], ["ID match only", "ID match only"])
        self.assertEqual(rows[0].source, Path("startup.cmd"))
        self.assertEqual(rows[0].line, 7)


if __name__ == "__main__":
    unittest.main()
