import threading
import time
import unittest
import io

from core import background_jobs


class BackgroundJobManagerTests(unittest.TestCase):
    def test_active_jobs_retain_all_dataset_references(self):
        owner = "job-dataset-reference-owner"
        entered = threading.Event()
        release = threading.Event()

        def worker():
            entered.set()
            release.wait(2)
            return {"ok": True}

        job, _ = background_jobs.submit(owner, "supervised", {
            "dataset_id": "a" * 32, "test_dataset_id": "b" * 32,
        }, 1, worker)
        self.assertTrue(entered.wait(2))
        self.assertEqual(background_jobs.referenced_dataset_ids(owner), {"a" * 32, "b" * 32})
        release.set()
        deadline = time.time() + 2
        while time.time() < deadline:
            current = background_jobs.get_job(owner, job["job_id"])
            if current["status"] == "completed":
                break
            time.sleep(0.01)
        self.assertEqual(background_jobs.referenced_dataset_ids(owner), set())
        self.assertTrue(background_jobs.delete_job(owner, job["job_id"]))

    def test_owner_isolation_result_and_duplicate_submission(self):
        owner = "job-test-owner-a"
        ready = threading.Event()

        def worker():
            ready.set()
            return {"run_id": "retained-run", "configuration": {"task": "fixture"}, "models": [{
                "algorithm_id": "fixture", "algorithm_name": "Fixture Estimator", "status": "success",
                "metrics": {"score": 0.75}, "details": {"actual": [1, 2], "predicted": [1, 2]},
                "inspection_contexts": [{"fold": 0}],
            }]}

        created, is_new = background_jobs.submit(owner, "fixture", {"config": {"seed": 42}}, 2, worker)
        self.assertTrue(is_new)
        duplicate, was_new = background_jobs.submit(owner, "fixture", {"config": {"seed": 42}}, 2, worker)
        self.assertFalse(was_new)
        self.assertEqual(created["job_id"], duplicate["job_id"])
        self.assertTrue(ready.wait(2))
        deadline = time.time() + 3
        while time.time() < deadline:
            current = background_jobs.get_job(owner, created["job_id"], include_result=True)
            if current["status"] == "completed":
                break
            time.sleep(0.01)
        self.assertEqual(current["status"], "completed")
        self.assertEqual(current["result"]["run_id"], "retained-run")
        self.assertEqual(current["result"]["configuration"], {"task": "fixture"})
        self.assertEqual(current["result"]["models"][0]["algorithm_name"], "Fixture Estimator")
        self.assertEqual(current["result"]["models"][0]["details"], {"actual": [1, 2], "predicted": [1, 2]})
        self.assertEqual(current["result"]["models"][0]["inspection_contexts"], [{"fold": 0}])
        self.assertIsNone(background_jobs.get_job("job-test-owner-b", created["job_id"], include_result=True))
        self.assertTrue(background_jobs.delete_job(owner, created["job_id"]))

    def test_cancel_is_cooperative_and_does_not_interrupt_current_operation(self):
        owner = "job-test-cancel-owner"
        entered = threading.Event()

        def worker():
            entered.set()
            while not background_jobs._current_job.get()[1].is_set():
                time.sleep(0.005)
            background_jobs.check_cancelled()

        job, _ = background_jobs.submit(owner, "cancel-fixture", {}, 1, worker)
        self.assertTrue(entered.wait(2))
        self.assertEqual(background_jobs.cancel_job(owner, job["job_id"])["status"], "cancelling")
        deadline = time.time() + 2
        while time.time() < deadline:
            current = background_jobs.get_job(owner, job["job_id"])
            if current["status"] == "cancelled":
                break
            time.sleep(0.01)
        self.assertEqual(current["status"], "cancelled")

    def test_structured_workload_mismatch_survives_as_a_failed_job_detail(self):
        owner = "job-test-workload-owner"

        def worker():
            error = RuntimeError("Workload needs explicit review.")
            error.response = {"code": "workload_estimate_mismatch", "estimated_fit_units": 5100}
            raise error

        job, _ = background_jobs.submit(owner, "workload-fixture", {}, 1, worker)
        deadline = time.time() + 2
        while time.time() < deadline:
            current = background_jobs.get_job(owner, job["job_id"])
            if current["status"] == "failed":
                break
            time.sleep(0.01)
        self.assertEqual(current["status"], "failed")
        self.assertEqual(current["error_details"]["estimated_fit_units"], 5100)


class BackgroundJobApiTests(unittest.TestCase):
    def test_supervised_job_loads_an_owned_dataset_in_the_worker_thread(self):
        import app as flask_app

        client = flask_app.app.test_client()
        uploaded = client.post("/api/preview", data={
            "dataset": (io.BytesIO(b"x,target\n0,a\n1,a\n2,b\n3,b\n4,a\n5,b\n6,a\n7,b\n"), "owned.csv"),
            "paradigm": "supervised",
        }, content_type="multipart/form-data")
        self.assertEqual(uploaded.status_code, 200, uploaded.get_json())
        dataset_id = uploaded.get_json()["dataset_id"]
        import dataset_store
        self.addCleanup(dataset_store.remove_dataset, dataset_id)
        response = client.post("/api/jobs", json={"operation": "supervised", "payload": {
            "dataset_id": dataset_id,
            "config": {"task": "classification", "roles": {"x": "num", "target": "target_clf"},
                        "algorithms": ["decision_tree_clf"], "evaluation_method": "holdout",
                        "test_size": 0.25, "random_state": 5},
        }})
        self.assertEqual(response.status_code, 202, response.get_json())
        job_id = response.get_json()["job"]["job_id"]
        deadline = time.time() + 8
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}?include_result=1").get_json()["job"]
            if state["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        self.assertEqual(state["status"], "completed", state.get("error"))
        self.assertEqual(state["result"]["models"][0]["status"], "success")

    def test_reinforcement_runs_through_job_api_and_returns_serialized_result(self):
        import app as flask_app

        client = flask_app.app.test_client()
        response = client.post("/api/jobs", json={
            "operation": "reinforcement",
            "payload": {"config": {
                "learning_paradigm": "reinforcement", "algorithms": ["q_learning"],
                "episodes": 1, "evaluation_episodes": 1, "max_steps_per_episode": 2,
                "environment": {"type": "GridWorld", "rows": 2, "columns": 2},
            }},
        })
        self.assertEqual(response.status_code, 202, response.get_json())
        job_id = response.get_json()["job"]["job_id"]
        deadline = time.time() + 5
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}?include_result=1").get_json()["job"]
            if state["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        self.assertEqual(state["status"], "completed", state.get("error"))
        self.assertEqual(state["result"]["learning_paradigm"], "reinforcement")
        self.assertEqual(state["result"]["models"][0]["status"], "success")



    def test_supervised_jobs_reuse_dataset_and_fit_only_selected_variants_on_shared_split(self):
        import app as flask_app
        import dataset_store
        from unittest.mock import patch
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC

        client = flask_app.app.test_client()
        requests = []

        def upload(name, offset=0):
            requests.append("upload")
            csv = "x,z,label,value\n" + "".join(
                f"{i + offset},{i % 7},{'a' if i % 2 else 'b'},{i * 2 + 1}\n" for i in range(40)
            )
            response = client.post("/api/preview", data={"dataset": (io.BytesIO(csv.encode()), name)})
            self.assertEqual(response.status_code, 200, response.get_json())
            dataset_id = response.get_json()["dataset_id"]
            self.addCleanup(dataset_store.remove_dataset, dataset_id)
            return dataset_id

        def run(dataset_id, config):
            requests.append("job")
            response = client.post("/api/jobs", json={"operation": "supervised", "payload": {
                "dataset_id": dataset_id, "config": config,
            }})
            self.assertEqual(response.status_code, 202, response.get_json())
            job_id = response.get_json()["job"]["job_id"]
            for _ in range(300):
                job = client.get(f"/api/jobs/{job_id}?include_result=1").get_json()["job"]
                if job["status"] not in {"queued", "running", "cancelling"}:
                    break
                time.sleep(0.02)
            self.assertEqual(job["status"], "completed", job.get("error"))
            models = job["result"]["models"]
            self.assertTrue(all(model["status"] == "success" for model in models), models)
            return models

        dataset_id = upload("original.csv")
        config = {"task": "classification", "roles": {"x": "num", "z": "num", "label": "target_clf"},
                  "algorithms": ["decision_tree_clf"], "evaluation_method": "holdout", "test_size": 0.25}
        self.assertEqual(len(run(dataset_id, config)), 1)
        self.assertEqual(len(run(dataset_id, {**config, "algorithms": ["naive_bayes"]})), 1)

        modes = [("logistic_regression", "solver", "lbfgs", "Logistic Regression — LBFGS"),
                 ("logistic_regression", "solver", "saga", "Logistic Regression — SAGA"),
                 ("svm", "kernel", "rbf", "SVC — RBF"),
                 ("svm", "kernel", "linear", "SVC — Linear")]
        instances = [{"instance_id": f"cfg_test_{index}", "algorithm_id": algorithm, "label": label,
                      "parameters": {axis: value}}
                     for index, (algorithm, axis, value, label) in enumerate(modes)]
        native_fits = []

        def capture_fit(original, axis):
            def fit(estimator, X, y, *args, **kwargs):
                native_fits.append((getattr(estimator, axis), X.tolist(), list(y)))
                return original(estimator, X, y, *args, **kwargs)
            return fit

        variant_config = {**config, "algorithms": ["logistic_regression", "svm"],
                          "primary_algorithms": [], "algorithm_instances": instances}
        with patch.object(LogisticRegression, "fit", capture_fit(LogisticRegression.fit, "solver")), \
             patch.object(SVC, "fit", capture_fit(SVC.fit, "kernel")):
            models = run(dataset_id, variant_config)
        self.assertCountEqual([model["name"] for model in models], [item[3] for item in modes])
        self.assertEqual({model["configuration_instance_id"] for model in models}, {item["instance_id"] for item in instances})
        self.assertCountEqual([fit[0] for fit in native_fits], [item[2] for item in modes])
        for _, features, targets in native_fits:
            self.assertEqual((features, targets), native_fits[0][1:])

        edited_id = upload("original_edited.csv", offset=100)
        self.assertNotEqual(edited_id, dataset_id)
        restored = client.get(f"/api/paradigms/supervised/datasets/{edited_id}?include_data=true").get_json()
        self.assertEqual(restored["preview"]["dataset_id"], edited_id)
        regression = {**config, "task": "regression", "algorithms": ["ridge_regression"],
                      "roles": {"x": "num", "z": "num", "value": "target_reg"}}
        self.assertEqual(len(run(restored["preview"]["dataset_id"], regression)), 1)
        self.assertEqual(requests, ["upload", "job", "job", "job", "upload", "job"])

        for session, unavailable in [(client, None), (flask_app.app.test_client(), dataset_id)]:
            rejected = session.post("/api/jobs", json={"operation": "supervised", "payload": {
                "dataset_id": unavailable, "config": config,
            }})
            self.assertEqual(rejected.status_code, 400)
            self.assertIn("missing, expired, or inaccessible", rejected.get_json()["error"])
        import os
        expired_mtime = time.time() - dataset_store.RETENTION_SECONDS - 60
        os.utime(dataset_store._meta_path(edited_id), (expired_mtime, expired_mtime))
        expired = client.post("/api/jobs", json={"operation": "supervised", "payload": {
            "dataset_id": edited_id, "config": config,
        }})
        self.assertEqual(expired.status_code, 400)
        self.assertIn("upload it again", expired.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
