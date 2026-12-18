"""Local-only tests. No provider credentials or external HTTP calls."""
import json
import os
import tempfile
import threading
import subprocess
import sys
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from pfc_agent.__main__ import command
from pfc_agent.runtime import allowed, serve, settings, start


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or self.headers["Authorization"] != "Bearer test" or body["model"] != "stub":
            return self.send_error(400)
        msg = json.dumps(dict(intent="test", say="ok", code="world['test'] = 42"))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(dict(choices=[dict(message=dict(content=msg))])).encode())


class AgentTest(unittest.TestCase):
    def test_redirected_cli_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PFC_HOME=tmp, PYTHONIOENCODING="cp1252")
            msg = "测试 🌱"
            proc = subprocess.run(
                [sys.executable, "-m", "pfc_agent", "--demo", "-p", msg],
                capture_output=True, env=env, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout.decode("utf-8"))
            self.assertIn(msg, result["reply"])
            self.assertFalse(result["failed"])

    def test_guard(self):
        self.assertTrue(allowed("world['a'] = {'x': [1, True, -2]}\nresult = world['a']"))
        for code in ["import math", "world.clear()", "while True: pass", "result = 3 * 4"]:
            self.assertFalse(allowed(code))

    def test_config(self):
        with self.assertRaises(ValueError):
            settings(Namespace(session="../outside"))
        with patch.dict(os.environ, dict(PFC_API_KEY="")):
            with self.assertRaises(ValueError):
                settings(Namespace(session="safe", demo=False))

    def test_runtime(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, dict(PFC_HOME=tmp)):
            s = start(Namespace(session="test", mode="drive", demo=True))
            self.addCleanup(s.db.close)
            s.warmup()
            self.assertEqual(command(s, "/world"), {})
            self.assertIsInstance(command(s, "/train"), str)
            self.assertFalse(command(s, "测试")["failed"])
            command(s, "/mode dry-run")
            command(s, "不提交")
            self.assertEqual(s.world, {"last": "测试"})
            self.assertIn("total_loss", command(s, "/train 1"))
            command(s, "/mode hybrid-veto")
            with HTTPServer(("127.0.0.1", 0), Handler) as http:
                from pfc_agent.core.llm_client import LLMClient
                s.llm = LLMClient(dict(api_base=f"http://127.0.0.1:{http.server_port}/v1", api_key="test"))
                s.state["model"] = "stub"
                thread = threading.Thread(target=http.serve_forever, daemon=True)
                thread.start()
                try:
                    self.assertEqual(command(s, "reply")["reply"], "ok")
                    self.assertEqual(s.world["test"], 42)
                finally:
                    http.shutdown()
                    thread.join()
            with patch.object(s.app, "run"), patch.object(s, "worker", lambda: None):
                serve(s, 8766, True)
            c = s.app.test_client()
            url = "http://127.0.0.1:8766"
            self.assertEqual(c.get(url + "/").status_code, 200)
            self.assertEqual(c.get(url + "/state").json["world"]["test"], 42)
            self.assertEqual(c.get(url + "/api/metrics").json["factual"], 3)
            self.assertEqual(c.post(url + "/api/train", json={"steps": -1}).status_code, 400)
            self.assertTrue(c.post(url + "/api/train", json={"steps": 1}).json["ok"])
            self.assertEqual(c.get(url + "/state", headers={"Origin": "https://invalid.example"}).status_code, 403)
            s.db.close()


if __name__ == "__main__":
    unittest.main()
