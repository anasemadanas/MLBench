import unittest

from app import server_bind_config
from run_production import production_config


class ServerBindConfigTests(unittest.TestCase):
    def test_defaults_preserve_existing_bind_behavior(self):
        self.assertEqual(server_bind_config({}), ("0.0.0.0", 5000))

    def test_host_and_port_are_configurable(self):
        self.assertEqual(
            server_bind_config({"MLBENCH_HOST": "127.0.0.1", "MLBENCH_PORT": "8765"}),
            ("127.0.0.1", 8765),
        )

    def test_invalid_host_and_port_fail_with_actionable_errors(self):
        with self.assertRaisesRegex(ValueError, "MLBENCH_HOST"):
            server_bind_config({"MLBENCH_HOST": "   "})
        for value in ("nope", "0", "65536", "-1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "MLBENCH_PORT"):
                server_bind_config({"MLBENCH_PORT": value})

    def test_production_requires_persistent_secret_and_uses_configured_bind(self):
        with self.assertRaisesRegex(ValueError, "MLBENCH_SESSION_SECRET"):
            production_config({"MLBENCH_SESSION_SECRET": "short"})
        self.assertEqual(
            production_config({"MLBENCH_SESSION_SECRET": "x" * 32, "MLBENCH_HOST": "127.0.0.1", "MLBENCH_PORT": "8765"}),
            ("127.0.0.1", 8765),
        )


if __name__ == "__main__":
    unittest.main()
