from contextlib import nullcontext
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import Mock, patch

from harness_tune.benchmarks.native_model_relay import Endpoint, model_relay


class UnixHTTPConnection(HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=5)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


class NativeModelRelayTest(unittest.TestCase):
    def test_openrouter_uses_default_endpoint_and_environment_key(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            Path, "home", return_value=Path(directory)
        ), patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=True):
            endpoint = Endpoint.from_pi("openrouter", "qwen/qwen4-35b-a3b")
        self.assertEqual(endpoint.url, "https://openrouter.ai/api/v1")
        self.assertEqual(endpoint.key, "test-key")
        self.assertEqual(endpoint.api, "openai-completions")
        self.assertEqual(endpoint.modalities, ("text", "image"))

    def test_only_selected_inference_is_forwarded_with_host_credentials(self):
        for api, route, auth_header, auth_value in (
            ("openai-completions", "/chat/completions", "Authorization", "Bearer private-key"),
            ("openai-responses", "/responses", "Authorization", "Bearer private-key"),
            ("anthropic-messages", "/messages", "x-api-key", "private-key"),
        ):
            with self.subTest(api=api), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                upstream = Mock()
                response = upstream.getresponse.return_value
                response.status = 200
                response.getheader.return_value = "text/event-stream"
                response.read1.side_effect = [b"data: hello\n\n", b""]
                endpoint = Endpoint("http://127.0.0.1/provider", "private-key", {}, api)
                with patch.object(Endpoint, "connection", return_value=nullcontext(upstream)):
                    with model_relay(root, endpoint, "selected", 5):
                        for target, model, expected_status in (
                            ("/v1" + route, "other", 400),
                            ("/v1" + route + "?key=untrusted", "selected", 400),
                            ("/v1" + route, "selected", 200),
                        ):
                            client = UnixHTTPConnection(root / "model.sock")
                            try:
                                client.request("POST", target, json.dumps({"model": model}),
                                               {"Authorization": "agent-credential"})
                                result = client.getresponse()
                                self.assertEqual(result.status, expected_status)
                                payload = result.read()
                                if expected_status == 200:
                                    self.assertEqual(payload, b"data: hello\n\n")
                            finally:
                                client.close()
                upstream.request.assert_called_once()
                _, path, body, headers = upstream.request.call_args.args
                self.assertEqual(path, "/provider" + route)
                self.assertEqual(json.loads(body)["model"], "selected")
                self.assertEqual(headers[auth_header], auth_value)
