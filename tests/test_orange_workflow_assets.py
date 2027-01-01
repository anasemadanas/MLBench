"""Static safety and structural checks for portable Orange workflow assets.

Pickle-formatted Orange settings are inspected as opcodes only. These tests never
deserialize or execute workflow payloads.
"""

import base64
import pickletools
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "Orange_Workflows"
EXPECTED_WORKFLOWS = {
    "Classification/Categorical_ID3.ows",
    "Classification/Categorical_Naive_Bayes.ows",
    "Classification/Decision_Tree_Entropy.ows",
    "Classification/Decision_Tree_Gini.ows",
    "Classification/Gaussian_Naive_Bayes.ows",
    "Classification/K_Nearest_Neighbors.ows",
    "Classification/Logistic_Regression.ows",
    "Classification/Random_Forest.ows",
    "Classification/SVM_RBF.ows",
    "Comparison/All_Classification_Models.ows",
    "Comparison/All_Regression_Models.ows",
    "Regression/Decision_Tree_Regressor.ows",
    "Regression/Linear_Regression.ows",
    "Regression/Random_Forest_Regressor.ows",
    "Regression/Ridge_Regression.ows",
}


def _pickle_strings_and_settings(payload):
    """Return opcode-level strings and adjacent scalar values without unpickling."""
    encoded = "".join(payload.split())
    operations = list(pickletools.genops(base64.b64decode(encoded, validate=True)))
    strings = [arg for operation, arg, _ in operations if isinstance(arg, str)]
    settings = {}
    for index, (operation, value, _) in enumerate(operations):
        if operation.name != "SHORT_BINUNICODE" or not isinstance(value, str):
            continue
        next_index = index + 1
        if operations[next_index][0].name == "MEMOIZE":
            next_index += 1
        following = operations[next_index : next_index + 1]
        if following and following[0][0].name in {"BININT1", "BININT2", "BININT", "BINFLOAT", "NEWTRUE", "NEWFALSE", "NONE"}:
            operation_name, scalar, _ = following[0]
            settings[value] = {
                "NEWTRUE": True,
                "NEWFALSE": False,
                "NONE": None,
            }.get(operation_name.name, scalar)
    return strings, settings


class OrangeWorkflowAssetTests(unittest.TestCase):
    def setUp(self):
        self.workflow_paths = sorted(ROOT.rglob("*.ows"))

    def test_inventory_contains_all_fifteen_workflows(self):
        actual = {path.relative_to(ROOT).as_posix() for path in self.workflow_paths}
        self.assertEqual(actual, EXPECTED_WORKFLOWS)

    def test_all_workflows_have_unique_ids_and_valid_link_references(self):
        for path in self.workflow_paths:
            with self.subTest(workflow=path.name):
                root = ET.parse(path).getroot()
                nodes = root.findall("./nodes/node")
                links = root.findall("./links/link")
                node_ids = [node.get("id") for node in nodes]
                link_ids = [link.get("id") for link in links]
                self.assertEqual(len(node_ids), len(set(node_ids)))
                self.assertEqual(len(link_ids), len(set(link_ids)))
                self.assertIn("File", {node.get("name") for node in nodes})
                self.assertTrue(all(node.get("qualified_name", "").startswith("Orange.widgets.") for node in nodes))
                self.assertTrue(all(node.get("project_name") == "Orange3" for node in nodes))
                for link in links:
                    self.assertIn(link.get("source_node_id"), node_ids)
                    self.assertIn(link.get("sink_node_id"), node_ids)
                    self.assertTrue(link.get("source_channel"))
                    self.assertTrue(link.get("sink_channel"))

    def test_saved_test_and_score_settings_use_five_folds(self):
        for path in self.workflow_paths:
            with self.subTest(workflow=path.name):
                root = ET.parse(path).getroot()
                nodes = {node.get("id"): node for node in root.findall("./nodes/node")}
                evaluator_ids = [node_id for node_id, node in nodes.items() if node.get("name") == "Test and Score"]
                self.assertEqual(len(evaluator_ids), 1)
                properties = root.findall("./node_properties/properties")
                evaluator = next(item for item in properties if item.get("node_id") == evaluator_ids[0])
                _, settings = _pickle_strings_and_settings(evaluator.text or "")
                self.assertEqual(settings.get("n_folds"), 5)
                self.assertEqual(settings.get("resampling"), 0)
                if "Classification" in path.parts or path.name == "All_Classification_Models.ows":
                    self.assertIs(settings.get("cv_stratified"), True)

    def test_saved_settings_contain_no_machine_specific_absolute_dataset_paths(self):
        absolute_path = re.compile(r"^(?:[A-Za-z]:[\\/]|/Users/|/home/)")
        for path in self.workflow_paths:
            with self.subTest(workflow=path.name):
                root = ET.parse(path).getroot()
                for prop in root.findall("./node_properties/properties"):
                    if prop.get("format") == "pickle":
                        strings, _ = _pickle_strings_and_settings(prop.text or "")
                    else:
                        strings = [prop.text or ""]
                    self.assertFalse(any(absolute_path.match(value) for value in strings))

    def test_canvas_titles_disclose_known_non_equivalences(self):
        expected = {
            "Classification/Categorical_ID3.ows": "not MLBench categorical ID3",
            "Classification/Categorical_Naive_Bayes.ows": "not categorical-only",
            "Classification/Gaussian_Naive_Bayes.ows": "not GaussianNB",
            "Classification/Decision_Tree_Gini.ows": "not sklearn Gini",
            "Classification/Decision_Tree_Entropy.ows": "not sklearn entropy",
            "Regression/Ridge_Regression.ows": "select L2 for Ridge",
        }
        for relative_path, title_fragment in expected.items():
            with self.subTest(workflow=relative_path):
                root = ET.parse(ROOT / relative_path).getroot()
                learner = next(node for node in root.findall("./nodes/node") if node.get("name") in {"Tree", "Tree (Orange; entropy)", "Naive Bayes", "Naive Bayes (Orange)", "Linear Regression"})
                self.assertIn(title_fragment.casefold(), learner.get("title", "").casefold())


if __name__ == "__main__":
    unittest.main()
