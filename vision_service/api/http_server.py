"""HTTP interface used by the brain and operators.

Routing is a pure ``handle(method, path, body, authorization)`` so it can be
tested without sockets; ``start`` only wraps it in a threading HTTP server.
Every route except ``/health`` requires ``Authorization: Bearer <token>``.
"""

from __future__ import annotations

import hmac
import json
import logging
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import unquote, urlsplit

from vision_service.gallery.management import ACTION_PATHS, FaceManagementService
from vision_service.gaze.controller import GazeController

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 16 * 1024
NOUNS = {"register_face": "registrations", "delete_face": "deletions", "cancel_register_face": "cancellations"}
NOT_FOUND = {"register_face": "registration_not_found", "delete_face": "deletion_not_found",
             "cancel_register_face": "cancellation_not_found"}


def load_or_create_token(env_value: str, token_file: Path) -> str:
    """Use the environment token, else a persistent random token file."""
    token = env_value.strip()
    if not token:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with token_file.open("x", encoding="utf-8") as handle:
                handle.write(secrets.token_urlsafe(32) + "\n")
        except FileExistsError:
            pass
        token = token_file.read_text(encoding="utf-8").strip()
    if len(token) < 24:
        raise ValueError("API token must contain at least 24 characters")
    return token


class VisionApi:
    def __init__(self, *, gaze: GazeController, management: FaceManagementService,
                 known_names: Callable[[], list[str]], gallery_people: Callable[[], list[dict[str, Any]]],
                 state: Callable[[], dict[str, Any]], health: Callable[[], dict[str, Any]],
                 token: str | None) -> None:
        self.gaze = gaze
        self.management = management
        self.known_names = known_names
        self.gallery_people = gallery_people
        self.state = state
        self.health = health
        self.token = token
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -------------------------------------------------------------- routing
    def _authorized(self, authorization: str) -> bool:
        if self.token is None:
            return True
        scheme, _, value = (authorization or "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(value.encode(), self.token.encode())

    def handle(self, method: str, raw_path: str, body: Any = None,
               authorization: str = "") -> tuple[int, dict[str, Any]]:
        path = urlsplit(raw_path).path.rstrip("/") or "/"
        if method == "GET" and path == "/health":
            report = self.health()
            return (HTTPStatus.OK if report.get("ready") else HTTPStatus.SERVICE_UNAVAILABLE), report
        if not self._authorized(authorization):
            return HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"}
        if method == "GET":
            return self._get(path)
        if method == "POST":
            if not isinstance(body, Mapping):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "json_object_required"}
            return self._post(path, dict(body))
        return HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "method_not_allowed"}

    def _get(self, path: str) -> tuple[int, dict[str, Any]]:
        if path == "/api/vision/state":
            return HTTPStatus.OK, {"ok": True, **self.state()}
        if path == "/api/face/people":
            return HTTPStatus.OK, {"ok": True, "people": self.gallery_people()}
        for action, base in ACTION_PATHS.items():
            if path == base:
                return HTTPStatus.OK, {"ok": True, NOUNS[action]: self.management.list_statuses(action=action)}
            if path.startswith(base + "/"):
                face_id = unquote(path[len(base) + 1:]).strip()
                status = self.management.get_status(face_id, action=action)
                if status is None:
                    return HTTPStatus.NOT_FOUND, {"ok": False, "error": NOT_FOUND[action], "face_id": face_id}
                return HTTPStatus.OK, {"ok": True, **status}
        return HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"}

    def _post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        request_id = body.get("request_id")
        if request_id is not None and not isinstance(request_id, str):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "request_id_must_be_string"}
        if path == "/api/vision/look_at":
            return self.gaze.look_at(body.get("target"), request_id=request_id,
                                     duration_ms=body.get("duration_ms", 0), known_names=self.known_names())
        if path == "/api/vision/release_gaze":
            return HTTPStatus.OK, self.gaze.release(request_id=request_id)
        handlers = {ACTION_PATHS["register_face"]: self.management.enqueue,
                    ACTION_PATHS["delete_face"]: self.management.enqueue_delete,
                    ACTION_PATHS["cancel_register_face"]: self.management.enqueue_cancel}
        if path in handlers:
            return handlers[path](body)
        return HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"}

    # ------------------------------------------------------------ transport
    def start(self, host: str, port: int) -> None:
        api = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self) -> None:
                super().setup()
                self.connection.settimeout(5.0)

            def _reply(self, status: int, payload: Mapping[str, Any]) -> None:
                data = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._reply(*api.handle("GET", self.path, None, self.headers.get("Authorization", "")))

            def do_POST(self) -> None:  # noqa: N802
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                if not 0 < length <= MAX_BODY_BYTES:
                    self._reply(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_content_length"})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._reply(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
                    return
                self._reply(*api.handle("POST", self.path, body, self.headers.get("Authorization", "")))

            def log_message(self, format: str, *args: Any) -> None:
                logger.info("http %s %s", self.client_address[0], format % args)

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name="http-api", daemon=True)
        self._thread.start()
        logger.info("HTTP API listening on %s:%s", host, self.port)

    @property
    def port(self) -> int | None:
        return int(self._server.server_address[1]) if self._server is not None else None

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
