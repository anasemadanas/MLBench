import json
import re
import unittest
from pathlib import Path

import app


ROOT = Path(__file__).resolve().parents[1]


def openapi_path(flask_rule):
    return re.sub(r"<([^>]+)>", r"{\1}", flask_rule)


class ApiDocumentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads((ROOT / "static" / "openapi.json").read_text(encoding="utf-8"))
        cls.client = app.app.test_client()

    def test_openapi_31_and_route_method_coverage(self):
        self.assertEqual(self.spec["openapi"], "3.1.0")
        actual = {
            (openapi_path(rule.rule), method.lower())
            for rule in app.app.url_map.iter_rules()
            if rule.rule.startswith("/api/") or rule.rule == "/reports"
            for method in rule.methods
            if method not in {"HEAD", "OPTIONS"}
        }
        documented = {
            (path, method)
            for path, item in self.spec["paths"].items()
            for method in item
            if method in {"get", "post", "put", "patch", "delete"}
        }
        self.assertEqual(actual, documented)
        operations = [operation for item in self.spec["paths"].values() for operation in item.values()]
        self.assertEqual(len({operation["operationId"] for operation in operations}), len(operations))

    def test_schema_references_and_required_api_contracts(self):
        schemas = self.spec["components"]["schemas"]
        refs = []
        def walk(value):
            if isinstance(value, dict):
                if isinstance(value.get("$ref"), str) and value["$ref"].startswith("#/components/schemas/"):
                    refs.append(value["$ref"].rsplit("/", 1)[1])
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(self.spec["paths"])
        self.assertTrue(refs)
        self.assertTrue(all(name in schemas for name in refs), sorted(set(refs) - set(schemas)))
        self.assertEqual(schemas["BatchPredictionUpload"]["required"], ["dataset"])
        self.assertIn("count/fraction", schemas["JsonObject"]["description"])
        self.assertIn("session", self.spec["components"]["securitySchemes"]["sessionCookie"]["name"])
        self.assertIn("X-CSRF-Token", self.spec["components"]["securitySchemes"]["sessionCookie"]["description"])
        job = self.spec["paths"]["/api/jobs"]["post"]
        self.assertEqual(job["responses"]["202"]["description"], "Job accepted or duplicate active job returned")
        self.assertIn("process-local", job["description"])

    def test_docs_page_and_spec_are_served_without_training(self):
        with self.client.get("/api-docs.html") as page, self.client.get("/openapi.json") as spec, self.client.get("/js/api-docs.mjs") as module:
            self.assertEqual(page.status_code, 200)
            self.assertEqual(spec.status_code, 200)
            self.assertEqual(module.status_code, 200)
            self.assertIn(b"Download OpenAPI JSON", page.data)
            self.assertIn(b"Send request", module.data)
            self.assertIn(b"window.confirm", module.data)
            self.assertIn(b"csrfFetch", module.data)
            self.assertEqual(json.loads(spec.data)["openapi"], "3.1.0")

    def test_405_diagnostic_logs_routing_metadata_without_query_or_body(self):
        with self.assertLogs(app.app.logger, level="WARNING") as captured:
            response = self.client.post("/api/health?token=do-not-log", data="secret-body")
        self.assertEqual(response.status_code, 405)
        message = "\n".join(captured.output)
        self.assertIn("method=POST", message)
        self.assertIn("path=/api/health", message)
        self.assertIn("GET", message.split("allowed=", 1)[1])
        self.assertNotIn("do-not-log", message)
        self.assertNotIn("secret-body", message)

    def test_navigation_and_examples_use_placeholders(self):
        html = (ROOT / "static" / "api-docs.html").read_text(encoding="utf-8")
        js = (ROOT / "static" / "js" / "api-docs.mjs").read_text(encoding="utf-8")
        navigation = (ROOT / "static" / "js" / "top-navigation.mjs").read_text(encoding="utf-8")
        self.assertIn('["REST API Documentation", "/api-docs.html"]', navigation)
        self.assertIn('href="/openapi.json"', html)
        self.assertIn("/api/auth/me", js)
        self.assertIn("/api/jobs", js)
        self.assertIn("<owned-dataset-id>", js)
        self.assertNotIn("Bearer ", js)

    def test_documented_supervised_configuration_matches_import_contract(self):
        config = {
            "schema_version": "1.0",
            "learning_paradigm": "supervised",
            "task": "classification",
            "roles": {"feature_a": "num", "feature_b": "num", "target": "target_clf"},
            "algorithms": ["random_forest_clf"],
            "evaluation_method": "stratified_kfold",
            "n_splits": 5,
            "repeats": 1,
            "random_state": 42,
        }
        validated = app.validate_paradigm_file("supervised", "config", config)
        self.assertEqual(validated["roles"]["target"], "target_clf")


if __name__ == "__main__":
    unittest.main()
