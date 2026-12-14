import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tela_nodes


class _FakeResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _json_response(payload, status=200):
    return _FakeResponse(status, json.dumps(payload).encode("utf-8"))


def _win_refused():
    return urllib.error.URLError(
        ConnectionRefusedError(10061, "No connection could be made because the target machine actively refused it")
    )


class TelaVideoRenderTest(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.out_path = os.path.join(self._tmpdir.name, "out.mp4")

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_transient_poll_error_retries_and_downloads_mp4(self):
        calls = []
        mp4_payload = b"\x00\x00\x00\x18ftypmp42fakevideo"
        poll_attempts = 0

        def fake_urlopen(req, timeout=600):
            nonlocal poll_attempts
            calls.append((req.get_method(), req.full_url))
            if req.get_method() == "POST" and req.full_url.endswith("/v1/videos"):
                return _json_response({"id": "vid_001", "status": "queued"}, status=202)
            if req.get_method() == "GET" and req.full_url.endswith("/v1/videos/vid_001"):
                poll_attempts += 1
                if poll_attempts == 1:
                    return _json_response({"id": "vid_001", "status": "in_progress"})
                if poll_attempts in (2, 3):
                    raise _win_refused()
                return _json_response({"id": "vid_001", "status": "completed"})
            if req.get_method() == "GET" and req.full_url.endswith("/v1/videos/vid_001/content"):
                return _FakeResponse(200, mp4_payload)
            if req.get_method() == "DELETE" and req.full_url.endswith("/v1/videos/vid_001"):
                return _json_response({"id": "vid_001", "deleted": True})
            raise AssertionError(f"unexpected request: {req.get_method()} {req.full_url}")

        with (
            mock.patch.object(tela_nodes, "RETRY_BUDGET_S", 1.0),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_INITIAL_S", 0.005),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_MAX_S", 0.01),
            mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(tela_nodes.time, "sleep"),
        ):
            (result_path,) = tela_nodes.TelaVideoRender().render(
                server_url="http://127.0.0.1:8765",
                prompt="test",
                size="768x1024",
                frames=73,
                seed=0,
                audio="generate",
                poll_interval_s=0.1,
                output_path=self.out_path,
            )

        self.assertEqual(result_path, self.out_path)
        with open(result_path, "rb") as fp:
            self.assertEqual(fp.read(), mp4_payload)
        self.assertEqual(poll_attempts, 4)
        self.assertEqual(calls[-1], ("DELETE", "http://127.0.0.1:8765/v1/videos/vid_001"))

    def test_transient_content_error_retries_and_downloads_mp4(self):
        calls = []
        mp4_payload = b"\x00\x00\x00\x18ftypmp42contentretry"
        content_attempts = 0

        def fake_urlopen(req, timeout=600):
            nonlocal content_attempts
            calls.append((req.get_method(), req.full_url))
            if req.get_method() == "POST" and req.full_url.endswith("/v1/videos"):
                return _json_response({"id": "vid_002", "status": "completed"}, status=202)
            if req.get_method() == "GET" and req.full_url.endswith("/v1/videos/vid_002/content"):
                content_attempts += 1
                if content_attempts == 1:
                    raise _win_refused()
                if content_attempts == 2:
                    raise TimeoutError("timed out")
                return _FakeResponse(200, mp4_payload)
            if req.get_method() == "DELETE" and req.full_url.endswith("/v1/videos/vid_002"):
                return _json_response({"id": "vid_002", "deleted": True})
            raise AssertionError(f"unexpected request: {req.get_method()} {req.full_url}")

        with (
            mock.patch.object(tela_nodes, "RETRY_BUDGET_S", 1.0),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_INITIAL_S", 0.005),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_MAX_S", 0.01),
            mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(tela_nodes.time, "sleep"),
        ):
            (result_path,) = tela_nodes.TelaVideoRender().render(
                server_url="http://127.0.0.1:8765",
                prompt="test",
                size="768x1024",
                frames=73,
                seed=0,
                audio="generate",
                poll_interval_s=0.1,
                output_path=self.out_path,
            )

        self.assertEqual(content_attempts, 3)
        with open(result_path, "rb") as fp:
            self.assertEqual(fp.read(), mp4_payload)
        self.assertEqual(calls[-1], ("DELETE", "http://127.0.0.1:8765/v1/videos/vid_002"))

    def test_exhausted_poll_errors_raise_without_deleting_job(self):
        calls = []

        def fake_urlopen(req, timeout=600):
            calls.append((req.get_method(), req.full_url))
            if req.get_method() == "POST" and req.full_url.endswith("/v1/videos"):
                return _json_response({"id": "vid_003", "status": "in_progress"}, status=202)
            if req.get_method() == "GET" and req.full_url.endswith("/v1/videos/vid_003"):
                raise _win_refused()
            raise AssertionError(f"unexpected request: {req.get_method()} {req.full_url}")

        with (
            mock.patch.object(tela_nodes, "RETRY_BUDGET_S", 0.03),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_INITIAL_S", 0.01),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_MAX_S", 0.01),
            mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tela_nodes.TelaVideoRender().render(
                    server_url="http://127.0.0.1:8765",
                    prompt="test",
                    size="768x1024",
                    frames=73,
                    seed=0,
                    audio="generate",
                    poll_interval_s=0.001,
                    output_path=self.out_path,
                )

        self.assertIn("tela serve unreachable", str(ctx.exception))
        self.assertNotIn("DELETE", [m for m, _ in calls])
        self.assertGreaterEqual(sum(1 for m, _ in calls if m == "GET"), 2)

    def test_exhausted_content_errors_raise_without_deleting_job(self):
        calls = []

        def fake_urlopen(req, timeout=600):
            calls.append((req.get_method(), req.full_url))
            if req.get_method() == "POST" and req.full_url.endswith("/v1/videos"):
                return _json_response({"id": "vid_004", "status": "completed"}, status=202)
            if req.get_method() == "GET" and req.full_url.endswith("/v1/videos/vid_004/content"):
                raise _win_refused()
            raise AssertionError(f"unexpected request: {req.get_method()} {req.full_url}")

        with (
            mock.patch.object(tela_nodes, "RETRY_BUDGET_S", 0.03),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_INITIAL_S", 0.01),
            mock.patch.object(tela_nodes, "RETRY_BACKOFF_MAX_S", 0.01),
            mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tela_nodes.TelaVideoRender().render(
                    server_url="http://127.0.0.1:8765",
                    prompt="test",
                    size="768x1024",
                    frames=73,
                    seed=0,
                    audio="generate",
                    poll_interval_s=0.001,
                    output_path=self.out_path,
                )

        self.assertIn("tela serve unreachable", str(ctx.exception))
        self.assertNotIn("DELETE", [m for m, _ in calls])

    def test_http_errors_fail_fast_without_retry_or_delete(self):
        for code in (404, 500):
            with self.subTest(code=code):
                calls = []

                def fake_urlopen(req, timeout=600):
                    calls.append((req.get_method(), req.full_url))
                    if req.get_method() == "POST":
                        return _json_response({"id": "vid_005", "status": "in_progress"}, status=202)
                    raise urllib.error.HTTPError(
                        req.full_url,
                        code,
                        "err",
                        {},
                        io.BytesIO(b'{"error":{"message":"boom"}}'),
                    )

                with (
                    mock.patch.object(tela_nodes, "RETRY_BUDGET_S", 30.0),
                    mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
                    mock.patch.object(tela_nodes.time, "sleep") as sleep_mock,
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        tela_nodes.TelaVideoRender().render(
                            server_url="http://127.0.0.1:8765",
                            prompt="test",
                            size="768x1024",
                            frames=73,
                            seed=0,
                            audio="generate",
                            poll_interval_s=0.01,
                            output_path=self.out_path,
                        )

                self.assertIn(f"tela serve HTTP {code}", str(ctx.exception))
                self.assertEqual(calls, [
                    ("POST", "http://127.0.0.1:8765/v1/videos"),
                    ("GET", "http://127.0.0.1:8765/v1/videos/vid_005"),
                ])
                self.assertEqual(sleep_mock.call_count, 1)

    def test_failed_job_deletes_server_record(self):
        calls = []

        def fake_urlopen(req, timeout=600):
            calls.append((req.get_method(), req.full_url))
            if req.get_method() == "POST":
                return _json_response({"id": "vid_006", "status": "queued"}, status=202)
            if req.get_method() == "GET":
                return _json_response({"id": "vid_006", "status": "failed", "error": {"message": "OOM"}})
            if req.get_method() == "DELETE":
                return _json_response({"id": "vid_006", "deleted": True})
            raise AssertionError(f"unexpected request: {req.get_method()} {req.full_url}")

        with (
            mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(tela_nodes.time, "sleep"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tela_nodes.TelaVideoRender().render(
                    server_url="http://127.0.0.1:8765",
                    prompt="test",
                    size="768x1024",
                    frames=73,
                    seed=0,
                    audio="generate",
                    poll_interval_s=0.01,
                    output_path=self.out_path,
                )

        self.assertIn("OOM", str(ctx.exception))
        self.assertEqual(calls[-1], ("DELETE", "http://127.0.0.1:8765/v1/videos/vid_006"))

    def test_local_http_server_roundtrip_with_transient_refusal(self):
        mp4_payload = b"\x00\x00\x00\x18ftypmp42localserver"
        state = {"polls": 0, "deleted": False}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code, content_type, body):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self._send(202, "application/json", json.dumps({"id": "vid_live", "status": "in_progress"}).encode())

            def do_GET(self):
                if self.path == "/v1/videos/vid_live":
                    state["polls"] += 1
                    status = "in_progress" if state["polls"] == 1 else "completed"
                    self._send(200, "application/json", json.dumps({"id": "vid_live", "status": status}).encode())
                elif self.path == "/v1/videos/vid_live/content":
                    self._send(200, "video/mp4", mp4_payload)
                else:
                    self._send(404, "application/json", b'{"error":{"message":"not found"}}')

            def do_DELETE(self):
                state["deleted"] = self.path == "/v1/videos/vid_live"
                self._send(200, "application/json", json.dumps({"id": "vid_live", "deleted": True}).encode())

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        real_urlopen = urllib.request.urlopen
        injected = {"done": False}

        def flaky_urlopen(req, timeout=600):
            if req.get_method() == "GET" and req.full_url.endswith("/v1/videos/vid_live") and state["polls"] == 1 and not injected["done"]:
                injected["done"] = True
                raise _win_refused()
            return real_urlopen(req, timeout=timeout)

        try:
            with (
                mock.patch.object(tela_nodes, "RETRY_BUDGET_S", 2.0),
                mock.patch.object(tela_nodes, "RETRY_BACKOFF_INITIAL_S", 0.01),
                mock.patch.object(tela_nodes, "RETRY_BACKOFF_MAX_S", 0.02),
                mock.patch.object(urllib.request, "urlopen", side_effect=flaky_urlopen),
            ):
                (result_path,) = tela_nodes.TelaVideoRender().render(
                    server_url=f"http://127.0.0.1:{port}",
                    prompt="live test",
                    size="768x1024",
                    frames=73,
                    seed=0,
                    audio="generate",
                    poll_interval_s=0.01,
                    output_path=self.out_path,
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        with open(result_path, "rb") as fp:
            self.assertEqual(fp.read(), mp4_payload)
        self.assertTrue(injected["done"])
        self.assertTrue(state["deleted"])


if __name__ == "__main__":
    unittest.main()
