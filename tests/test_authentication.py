import io
import tempfile
import sqlite3
from contextlib import closing
import unittest
from pathlib import Path
from unittest.mock import patch

import auth_store
import app as app_module
import benchmark_report_store
import dataset_store
import model_store
import tree_visualization
import init_admin
from app import app


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.db = patch.object(auth_store, "DB_PATH", root / "accounts.sqlite3")
        self.uploads = patch.object(dataset_store, "UPLOAD_DIR", root / "uploads")
        self.db.start(); self.uploads.start(); auth_store.initialize()
        app_module._AUTH_ATTEMPTS.clear()
        self.guest = app.test_client(); self.first = app.test_client(); self.second = app.test_client()
        benchmark_report_store.clear()
        model_store.clear(); tree_visualization.clear()

    def tearDown(self):
        benchmark_report_store.clear()
        model_store.clear(); tree_visualization.clear()
        self.uploads.stop(); self.db.stop(); self.temp.cleanup()

    def token(self, client):
        client.get("/account.html").close()
        return next(cookie.value for cookie in client._cookies.values() if cookie.key == "mlbench_csrf")

    def post(self, client, url, data):
        return client.post(url, json=data, headers={"X-CSRF-Token": self.token(client)})

    def test_registration_login_logout_and_password_change(self):
        result = self.post(self.first, "/api/auth/register", {"username": "first", "password": "long-secret-123"})
        self.assertEqual(result.status_code, 201)
        account = auth_store.by_username("first")
        self.assertNotEqual(account["password_hash"], "long-secret-123")
        self.assertNotIn("password_hash", str(result.json))
        self.assertEqual(self.first.get("/api/auth/me").json["account"]["username"], "first")
        self.assertEqual(self.first.post("/api/auth/logout").status_code, 403)
        old_cookie = next(cookie.value for cookie in self.first._cookies.values() if cookie.key == app.config["SESSION_COOKIE_NAME"])
        self.assertEqual(self.post(self.first, "/api/auth/logout", {}).status_code, 200)
        replayed = app.test_client(); replayed.set_cookie(app.config["SESSION_COOKIE_NAME"], old_cookie)
        self.assertEqual(replayed.get("/api/models").status_code, 200)
        self.assertIsNone(self.first.get("/api/auth/me").json["account"])
        self.assertEqual(self.post(self.first, "/api/auth/login", {"username": "first", "password": "wrong"}).status_code, 401)
        self.assertEqual(self.post(self.first, "/api/auth/login", {"username": "first", "password": "long-secret-123"}).status_code, 200)
        self.assertEqual(self.post(self.first, "/api/auth/password", {"current_password": "long-secret-123", "new_password": "new-secret-123"}).status_code, 200)
        self.assertEqual(self.post(self.first, "/api/auth/login", {"username": "first", "password": "long-secret-123"}).status_code, 401)
        self.assertEqual(self.post(self.first, "/api/auth/login", {"username": "first", "password": "new-secret-123"}).status_code, 200)

    def test_two_accounts_and_guest_cannot_access_dataset_or_report(self):
        self.post(self.first, "/api/auth/register", {"username": "first", "password": "long-secret-123"})
        self.post(self.second, "/api/auth/register", {"username": "second", "password": "long-secret-123"})
        response = self.first.post("/api/preview", data={"dataset": (io.BytesIO(b"feature,target\n1,a\n2,b\n"), "small.csv")}, headers={"X-CSRF-Token": self.token(self.first)})
        self.assertEqual(response.status_code, 200, response.json)
        dataset_id = response.json["dataset_id"]
        self.assertEqual(self.second.get(f"/api/datasets/{dataset_id}").status_code, 404)
        self.assertEqual(self.guest.get(f"/api/datasets/{dataset_id}").status_code, 404)
        self.assertEqual(self.first.get(f"/api/datasets/{dataset_id}?include_data=true").status_code, 200)
        report = {"result": {"models": []}}
        report_id = self.post(self.first, "/api/reports", report).json["report_id"]
        self.assertEqual(self.second.get(f"/api/reports/{report_id}").status_code, 404)
        self.assertEqual(self.guest.get(f"/api/reports/{report_id}").status_code, 404)
        self.assertEqual(self.first.get(f"/api/reports/{report_id}").status_code, 200)

    def test_admin_role_deactivation_and_last_admin_protection(self):
        admin = auth_store.create("root", "long-secret-123", admin=True)
        auth_store.create("ordinary", "long-secret-123")
        self.assertEqual(self.post(self.first, "/api/auth/login", {"username": "root", "password": "long-secret-123"}).status_code, 200)
        self.assertEqual(self.post(self.second, "/api/auth/login", {"username": "ordinary", "password": "long-secret-123"}).status_code, 200)
        self.assertEqual(self.second.get("/api/admin/users").status_code, 403)
        self.assertEqual(self.first.get("/api/admin/users").status_code, 200)
        self.assertEqual(self.first.patch(f"/api/admin/users/{admin['id']}", json={"active": False}, headers={"X-CSRF-Token": self.token(self.first)}).status_code, 400)
        ordinary = auth_store.by_username("ordinary")
        changed = self.first.patch(f"/api/admin/users/{ordinary['id']}", json={"quotas": {"auth_attempts_per_5_minutes": 2}}, headers={"X-CSRF-Token": self.token(self.first)})
        self.assertEqual(changed.status_code, 200)
        self.assertEqual(changed.json["quotas"]["auth_attempts_per_5_minutes"], 2)
        denied_raise = self.first.patch(
            f"/api/admin/users/{ordinary['id']}",
            json={"quotas": {"datasets": auth_store.DEFAULT_QUOTAS["datasets"] + 1}},
            headers={"X-CSRF-Token": self.token(self.first)},
        )
        self.assertEqual(denied_raise.status_code, 400)
        self.assertEqual(self.post(self.second, "/api/auth/login", {"username": "ordinary", "password": "wrong"}).status_code, 401)
        self.assertEqual(self.post(self.second, "/api/auth/login", {"username": "ordinary", "password": "wrong"}).status_code, 401)
        self.assertEqual(len(app_module._AUTH_ATTEMPTS[("login_account", "ordinary")]), 2)
        self.assertEqual(self.first.patch(f"/api/admin/users/{ordinary['id']}", json={"active": False}, headers={"X-CSRF-Token": self.token(self.first)}).status_code, 200)
        stale = self.second.get("/api/auth/me")
        self.assertEqual(stale.status_code, 200)
        self.assertIsNone(stale.json["account"])

    def test_model_export_prediction_and_tree_artifact_are_owner_scoped(self):
        self.post(self.first, "/api/auth/register", {"username": "first", "password": "long-secret-123"})
        self.post(self.second, "/api/auth/register", {"username": "second", "password": "long-secret-123"})
        owner = "user:" + auth_store.by_username("first")["id"]
        model = model_store.save(owner, {"safe": True}, {"name": "example"})
        model_id = model["model_id"]
        self.assertEqual(self.second.get(f"/api/models/{model_id}/download").status_code, 404)
        self.assertEqual(self.guest.get(f"/api/models/{model_id}/download").status_code, 404)
        self.assertEqual(self.first.get(f"/api/models/{model_id}/download").status_code, 200)
        self.assertEqual(self.second.post(f"/api/models/{model_id}/predict", json={"values": {}}, headers={"X-CSRF-Token": self.token(self.second)}).status_code, 404)
        tree_visualization.save("run", "decision_tree_clf", 0, 1, {"tree": {"nodes": []}}, owner=owner)
        self.assertEqual(self.second.get("/api/visualizations/run/decision_tree_clf").status_code, 404)
        self.assertEqual(self.first.get("/api/visualizations/run/decision_tree_clf").status_code, 200)

    def test_guest_isolation_quota_and_origin_rejection(self):
        another_guest = app.test_client()
        with patch.dict(auth_store.GUEST_QUOTAS, {"datasets": 1}):
            first = self.guest.post("/api/preview", data={"dataset": (io.BytesIO(b"x,target\n1,a\n2,b\n"), "guest.csv")})
            self.assertEqual(first.status_code, 200)
            self.assertEqual(another_guest.get(f"/api/datasets/{first.json['dataset_id']}").status_code, 404)
            second = self.guest.post("/api/preview", data={"dataset": (io.BytesIO(b"x,target\n1,a\n2,b\n"), "second.csv")})
            self.assertEqual(second.status_code, 507)
            self.assertIn("quota", second.json["error"])
        blocked = self.guest.post("/api/preview", headers={"Origin": "https://evil.example"})
        self.assertEqual(blocked.status_code, 403)
        with patch.dict(auth_store.GUEST_QUOTAS, {"dataset_bytes": 1}), patch.object(dataset_store, "_uploaded_size", return_value=0):
            too_large = another_guest.post("/api/preview", data={"dataset": (io.BytesIO(b"x,target\n1,a\n2,b\n"), "large.csv")})
            self.assertEqual(too_large.status_code, 507)
            self.assertIn("quota", too_large.json["error"])

    def test_guest_and_ordinary_account_have_equal_public_limits_and_access(self):
        guest_info = self.guest.get("/api/auth/me").json
        self.assertTrue(guest_info["guest_access"])
        self.post(self.first, "/api/auth/register", {"username": "ordinary", "password": "long-secret-123"})
        account_id = auth_store.by_username("ordinary")["id"]
        with auth_store._connect() as db:
            db.execute(
                "UPDATE users SET datasets=20, dataset_bytes=?, models=5, artifact_bytes=?, prediction_requests_per_minute=30 WHERE id=?",
                (128 * 1024 * 1024, 32 * 1024 * 1024, account_id),
            )
        account_info = self.first.get("/api/auth/me").json
        self.assertEqual(
            {key: account_info["quotas"][key] for key in guest_info["quotas"]},
            guest_info["quotas"],
        )
        self.assertEqual(
            self.guest.get("/api/algorithms").json["workload_limits"],
            self.first.get("/api/algorithms").json["workload_limits"],
        )
        with patch.object(app_module, "GUEST_ACCESS", False):
            for path in (
                "/", "/index.html", "/advisor.html", "/dashboard.html",
                "/statistical-analysis.html", "/model-manager.html", "/jobs.html",
                "/knowledge-center.html", "/api-docs.html", "/account.html",
                "/tree-visualization.html", "/api/jobs", "/api/models", "/api/health",
            ):
                with self.subTest(path=path):
                    with self.guest.get(path) as guest_response, self.first.get(path) as account_response:
                        self.assertEqual(guest_response.status_code, 200)
                        self.assertEqual(account_response.status_code, 200)

    def test_expired_account_session_falls_back_to_isolated_guest_access(self):
        self.post(self.first, "/api/auth/register", {"username": "ordinary", "password": "long-secret-123"})
        response = self.first.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(b"feature,target\n1,a\n2,b\n"), "owned.csv")},
            headers={"X-CSRF-Token": self.token(self.first)},
        )
        self.assertEqual(response.status_code, 200, response.json)
        dataset_id = response.json["dataset_id"]
        auth_store.invalidate_sessions(auth_store.by_username("ordinary")["id"])
        with self.first.get("/") as response:
            self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.first.get("/api/auth/me").json["account"])
        self.assertEqual(self.first.get(f"/api/datasets/{dataset_id}").status_code, 404)

    def test_password_change_invalidates_other_sessions_and_login_attempts_are_bounded(self):
        self.post(self.first, "/api/auth/register", {"username": "first", "password": "long-secret-123"})
        self.assertEqual(self.post(self.second, "/api/auth/login", {"username": "first", "password": "long-secret-123"}).status_code, 200)
        self.assertEqual(self.post(self.first, "/api/auth/password", {"current_password": "long-secret-123", "new_password": "new-secret-123"}).status_code, 200)
        self.assertEqual(self.second.get("/api/models").status_code, 200)
        for index in range(9):
            self.post(self.first, "/api/auth/login", {"username": "first", "password": "wrong"})
        self.assertEqual(self.post(self.first, "/api/auth/login", {"username": "first", "password": "wrong"}).status_code, 429)

    def test_v1_account_database_migrates_explicitly_to_v2(self):
        legacy = Path(self.temp.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy)) as db, db:
            db.execute("""CREATE TABLE users (id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL, role TEXT NOT NULL, active INTEGER NOT NULL,
                session_version INTEGER NOT NULL, created_at INTEGER NOT NULL, datasets INTEGER NOT NULL,
                dataset_bytes INTEGER NOT NULL, models INTEGER NOT NULL, artifact_bytes INTEGER NOT NULL,
                concurrent_benchmarks INTEGER NOT NULL, prediction_requests_per_minute INTEGER NOT NULL)""")
            db.execute("PRAGMA user_version=1")
        with patch.object(auth_store, "DB_PATH", legacy):
            auth_store.initialize()
            with closing(sqlite3.connect(legacy)) as db, db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 2)
                columns = {row[1] for row in db.execute("PRAGMA table_info(users)")}
                self.assertIn("auth_attempts_per_5_minutes", columns)

    def test_admin_initialization_requires_local_prompt_and_creates_no_default(self):
        self.assertEqual(auth_store.list_users(), [])
        with patch("sys.stdin.isatty", return_value=False), self.assertRaises(SystemExit):
            init_admin.main()
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="localadmin"), patch("getpass.getpass", side_effect=["long-secret-123", "long-secret-123"]):
            init_admin.main()
        self.assertEqual(auth_store.by_username("localadmin")["role"], "admin")
        with patch("sys.stdin.isatty", return_value=True), self.assertRaises(SystemExit):
            init_admin.main()


if __name__ == "__main__":
    unittest.main()
