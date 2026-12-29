"""The shipped code must not know any single task.

The kit's fair-play text (docs/rules.md at 5cf736f) forbids hard-coded answers and code that
detects a task to branch on it, "dev tasks included", and Kaggle disqualifies hard-coded
outputs. This test keeps a tuning session from putting such text back.
"""

import ast
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHIPPED = [REPO / "harness.py", REPO / "serve.py", *sorted((REPO / "ple_agent").glob("*.py"))]

# ids of eval/dev_set.yaml, as written and as they appear in container paths
DEV_TASKS = """data-hall-mep-routing fire-test-validation-memo eor-review-corrections foundation-strategy
landscape-sheet-revision data-center-site-model engineers-estimate-check footing-settlement-verification
solar-supplemental-review solar-witness-test-package frame-extension-method fire-solve-convergence
les-mesh-resolution mv-conveyance-study data-hall-device-takeoff division-26-specifications
heat-rejection-life-cycle-cost cooling-water-flush-plan wind-diaphragm-shear seismic-diaphragm-shear
roof-deck-design fill-compaction-acceptance shoring-design-verification emergency-spillway-check
pre-application-capacity-response permission-to-operate-memo backfeed-energization-reply lv-cable-sizing""".split()

# project document codes, deliverable members and values that belonged to one dev task
TASK_TEXT = re.compile(
    r"flush_plan|chemistry_plan|CHEM_CLEAN|DRAIN_RINSE|PASSIVATE|skid_id|1128|"
    r"UFC 3-230-13|23 25 16|23 21 16|DOE-HDBK|OBD-DC2|EOR-DC|NORDECK|"
    r"\b(?:SW-0\d|VD-0\d|CX-0\d|SI-0\d|TM-4|M-60\d)\b")


def code_only(path: Path) -> str:
    """What runs or reaches the model: comments and docstrings may tell the history."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                node.body[0] = ast.Pass()
    text = "\n".join(node.value for node in ast.walk(tree)
                     if isinstance(node, ast.Constant) and isinstance(node.value, str))
    text += "\n" + ast.unparse(tree).replace("\\n", "\n")
    # a script kept in a string carries comments of its own
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


class GeneralityTest(unittest.TestCase):
    def test_no_dev_task_is_named_in_the_shipped_code(self):
        for path in SHIPPED:
            text = code_only(path).lower()
            for task in DEV_TASKS:
                self.assertNotIn(task, text, path.name)
                self.assertNotIn(task.replace("-", "_"), text, path.name)

    def test_no_text_of_one_task_reaches_the_others(self):
        for path in SHIPPED:
            found = sorted(set(TASK_TEXT.findall(code_only(path))))
            self.assertEqual(found, [], path.name)


if __name__ == "__main__":
    unittest.main()
