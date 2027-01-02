import unittest
from pathlib import Path

import app as application


class NavigationAndAdvisorRoutes(unittest.TestCase):
    def setUp(self):
        self.client = application.app.test_client()

    def test_original_benchmark_is_the_landing_page(self):
        landing = self.client.get("/")
        benchmark = self.client.get("/index.html")
        self.assertEqual(landing.status_code, 200)
        self.assertIn(b"ML Benchmark &amp; Visualization Studio", landing.data)
        self.assertNotIn(b"Workspace Overview", landing.data)
        self.assertEqual(benchmark.status_code, 200)
        self.assertIn(b"ML Benchmark &amp; Visualization Studio", benchmark.data)
        self.assertIn(b"Analyze &amp; Recommend", landing.data)
        self.assertIn(b"/js/top-navigation.mjs", landing.data)
        self.assertNotIn(b"workspace-shell", landing.data)
        landing.close()
        benchmark.close()

    def test_advisor_and_job_manager_have_served_pages(self):
        for path, marker in (("/advisor.html", b"Smart Dataset Advisor"), ("/jobs.html", b"Background Job Manager")):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(marker, response.data)
                self.assertIn(b"/js/top-navigation.mjs", response.data)
                response.close()

    def test_horizontal_navigation_groups_and_access_rules(self):
        root = Path(__file__).resolve().parents[1]
        navigation = (root / "static/js/top-navigation.mjs").read_text(encoding="utf-8")
        styles = (root / "static/css/top-navigation.css").read_text(encoding="utf-8")
        for label in ("Supervised", "Unsupervised", "Advanced", "Tools", "Resources"):
            self.assertIn(f'["{label}"', navigation)
        self.assertIn('accountSummary.textContent = "Account"', navigation)
        self.assertIn('if (info.account?.role === "admin")', navigation)
        self.assertIn('csrfFetch("/api/auth/logout", { method: "POST" })', navigation)
        self.assertIn("@media(max-width:640px)", styles)
        self.assertNotIn("workspace-shell", navigation + styles)


if __name__ == "__main__":
    unittest.main()
