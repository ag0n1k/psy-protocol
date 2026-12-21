import http.server
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / 'infra' / 'macos' / 'watchdog.sh'


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(404)
        self.end_headers()

    def log_message(self, *args):
        pass


class HealthyPathTest(unittest.TestCase):
    """Только здоровый путь: нездоровый дёргает настоящие orb/docker/launchctl."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name)
        script_dir = self.project / 'infra' / 'macos'
        script_dir.mkdir(parents=True)
        self.script = script_dir / 'watchdog.sh'
        shutil.copy(SCRIPT, self.script)
        self.logs = self.project / 'logs'
        self.marker = self.logs / '.watchdog_recovering'
        self.server = http.server.HTTPServer(('127.0.0.1', 0), _Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def run_watchdog(self) -> int:
        env = dict(
            os.environ,
            PSY_WATCHDOG_HEALTH_URL=f'http://127.0.0.1:{self.server.server_port}/',
        )
        return subprocess.run(['bash', str(self.script)], env=env, timeout=30).returncode

    def log_text(self) -> str:
        log = self.logs / 'watchdog.log'
        return log.read_text() if log.exists() else ''

    def test_healthy_without_marker_is_silent(self):
        self.assertEqual(self.run_watchdog(), 0)
        self.assertEqual(self.log_text(), '')

    def test_self_healed_outage_closes_incident(self):
        self.logs.mkdir()
        self.marker.touch()
        self.assertEqual(self.run_watchdog(), 0)
        self.assertTrue(self.log_text().rstrip().endswith('INFO recovery finished'))
        self.assertFalse(self.marker.exists())


if __name__ == '__main__':
    unittest.main()
