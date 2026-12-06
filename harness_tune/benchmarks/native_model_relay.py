"""Model-only network access for isolated benchmark trials."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from threading import Thread
from urllib.parse import urlsplit

from harness_tune.agents.pi_agent import PiCodingAgent


ROUTES = {"openai-completions": "/chat/completions", "openai-responses": "/responses",
          "anthropic-messages": "/messages"}


class EndpointUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Endpoint:
    url: str
    key: str = field(repr=False)
    compat: dict
    api: str = "openai-completions"
    modalities: tuple[str, ...] = ("text",)

    @classmethod
    def from_pi(cls, provider, model=None):
        path = Path.home() / ".pi" / "agent" / "models.json"
        config = json.loads(path.read_text()).get("providers", {}).get(provider, {}) if path.is_file() else {}
        defaults = {
            "google": ("https://generativelanguage.googleapis.com/v1beta/openai", "openai-completions",
                       ("GEMINI_API_KEY", "GOOGLE_API_KEY"), ("text", "image")),
            "openai": ("https://api.openai.com/v1", "openai-responses", ("OPENAI_API_KEY",), ("text", "image")),
            "anthropic": ("https://api.anthropic.com/v1", "anthropic-messages",
                          ("ANTHROPIC_API_KEY",), ("text", "image")),
            "openrouter": ("https://openrouter.ai/api/v1", "openai-completions",
                           ("OPENROUTER_API_KEY",), ("text", "image")),
        }
        default_url, default_api, key_names, default_modalities = defaults.get(
            provider, ("", "openai-completions", (), ("text",))
        )
        configured_url = config.get("baseUrl", default_url)
        override = os.environ.get("HARNESS_NATIVE_MODEL_URL")
        url = override or configured_url
        selected = next((entry for entry in config.get("models", []) if entry.get("id") == model), {})
        api = os.environ.get("HARNESS_NATIVE_MODEL_API") or (
            "openai-completions" if override and override != configured_url
            else selected.get("api", config.get("api", default_api))
        )
        key = os.environ.get("HARNESS_NATIVE_MODEL_KEY")
        if key is None and url == configured_url:
            configured = config.get("apiKey", "")
            if not isinstance(configured, str) or configured.startswith("!"):
                raise EndpointUnavailable("Set HARNESS_NATIVE_MODEL_KEY for this provider's credential mechanism")
            if configured:
                key = os.environ.get(configured, configured)
            elif url == default_url:
                auth_path = path.with_name("auth.json")
                auth = json.loads(auth_path.read_text()).get(provider, {}) if auth_path.is_file() else {}
                stored = auth.get("key") if isinstance(auth, dict) and auth.get("type") == "api_key" else None
                key = next((os.environ[name] for name in key_names if os.environ.get(name)), None) or stored
        parsed = urlsplit(url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment):
            raise EndpointUnavailable(f"No valid model URL configured for provider {provider}")
        if api not in ROUTES:
            raise EndpointUnavailable(f"Provider {provider} uses unsupported model API {api}")
        if url == default_url and key_names and not key:
            raise EndpointUnavailable(f"Missing API key for provider {provider}")
        modalities = selected.get("input", default_modalities if url == default_url else ("text",))
        if not isinstance(modalities, (list, tuple)):
            raise EndpointUnavailable(f"Invalid input capabilities for {provider}")
        return cls(url, key or "", PiCodingAgent.resolve_provider_compat(provider) or {},
                   api, ("text", "image") if "image" in modalities else ("text",))

    @property
    def route(self):
        return ROUTES[self.api]

    def probe(self):
        with self.connection(5):
            pass

    @contextmanager
    def connection(self, timeout):
        url = urlsplit(self.url)
        connection_type = HTTPSConnection if url.scheme == "https" else HTTPConnection
        connection = connection_type(url.hostname, url.port, timeout=timeout)
        try:
            connection.connect()
            yield connection
        finally:
            connection.close()


@contextmanager
def model_relay(directory, endpoint, model, timeout):
    """Expose inference for the selected model, with host-side credentials."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.path != "/v1" + endpoint.route or not 0 < length <= 32 * 1024**2:
                    self.send_error(400)
                    return
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or body.get("model") != model:
                    self.send_error(400)
                    return
                headers = {"Content-Type": "application/json"}
                if endpoint.api == "anthropic-messages":
                    headers["anthropic-version"] = "2023-06-01"
                    if endpoint.key:
                        headers["x-api-key"] = endpoint.key
                elif endpoint.key:
                    headers["Authorization"] = f"Bearer {endpoint.key}"
                path = urlsplit(endpoint.url).path.rstrip("/") + endpoint.route
                with endpoint.connection(timeout) as connection:
                    connection.request("POST", path, json.dumps(body), headers)
                    response = connection.getresponse()
                    self.send_response(response.status)
                    self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
                    self.end_headers()
                    while chunk := response.read1(65536):
                        self.wfile.write(chunk)
            except (ValueError, OSError, HTTPException):
                self.close_connection = True

    class Server(ThreadingUnixStreamServer):
        daemon_threads = True

        def get_request(self):
            request, address = super().get_request()
            request.settimeout(timeout)
            return request, address

    with Server(str(directory / "model.sock"), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()
