"""
Lightweight local HTTP server for the human review UI.

Serves the static reviewer page and provides JSON API endpoints for
loading review packets and saving reviewer scores. No external network
calls are made — everything is local file I/O.

Usage:
    .venv/bin/python -m tools.reviewer_ui.server --packet review-packet.json
    .venv/bin/python -m tools.reviewer_ui.server --packet review-packet.json --port 8099
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any

from benchmarks.review_packets import load_scores, save_scores, validate_score

_STATIC_DIR = Path(__file__).parent / "static"
_DEFAULT_PORT = 8099


class ReviewerHandler(SimpleHTTPRequestHandler):
    """Serves static files and review API endpoints."""

    packet_path: Path  # set on class before server starts
    scores_path: Path  # set on class before server starts

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Serve static files from the static/ directory
        super().__init__(*args, directory=str(_STATIC_DIR), **kwargs)

    def do_GET(self) -> None:
        if self.path == "/api/packet":
            self._serve_json_file(self.packet_path)
        elif self.path == "/api/scores":
            self._serve_scores()
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path == "/api/scores":
            self._handle_save_score()
        else:
            self.send_error(404, "Not Found")

    def _serve_json_file(self, path: Path) -> None:
        if not path.exists():
            self.send_error(404, f"File not found: {path.name}")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_scores(self) -> None:
        if not self.scores_path.exists():
            body = b"[]"
        else:
            body = self.scores_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_save_score(self) -> None:
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "Empty request body")
            return

        raw = self.rfile.read(content_length)
        try:
            score = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._send_json_error(400, f"Invalid JSON: {exc}")
            return

        errors = validate_score(score)
        if errors:
            self._send_json_error(422, "; ".join(errors))
            return

        # Load existing scores, append, save
        existing: list[dict[str, Any]] = []
        if self.scores_path.exists():
            try:
                existing = load_scores(self.scores_path)
            except (json.JSONDecodeError, ValueError):
                existing = []

        existing.append(score)
        try:
            save_scores(existing, self.scores_path)
        except ValueError as exc:
            self._send_json_error(500, f"Save error: {exc}")
            return

        body = json.dumps({"ok": True, "total_scores": len(existing)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json_error(self, code: int, message: str) -> None:
        body = json.dumps({"error": message}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quieter logging
        sys.stderr.write(f"[reviewer-ui] {format % args}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local human review UI server.",
        prog="python -m tools.reviewer_ui.server",
    )
    parser.add_argument(
        "--packet",
        type=str,
        required=True,
        help="Path to the review packet JSON file.",
    )
    parser.add_argument(
        "--scores-dir",
        type=str,
        default=None,
        help="Directory to save scores (default: same directory as packet).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_DEFAULT_PORT,
        help=f"Port to serve on (default: {_DEFAULT_PORT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    packet_path = Path(args.packet)
    if not packet_path.exists():
        print(f"ERROR: Packet file not found: {packet_path}", file=sys.stderr)
        return 1

    if args.scores_dir:
        scores_dir = Path(args.scores_dir)
    else:
        scores_dir = packet_path.parent

    scores_path = scores_dir / f"{packet_path.stem}-scores.json"

    # Set class-level paths for the handler
    ReviewerHandler.packet_path = packet_path
    ReviewerHandler.scores_path = scores_path

    server = HTTPServer(("127.0.0.1", args.port), ReviewerHandler)
    print(f"Reviewer UI running at http://127.0.0.1:{args.port}")
    print(f"Packet: {packet_path}")
    print(f"Scores: {scores_path}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
