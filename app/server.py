"""Dependency-free HTTP app: JSON API + one static page.

Standard library only, on purpose. FastAPI would be nicer to read, but this runs
on any machine with Python 3.10+, with no venv, no pip and no network - which is
the difference between "works at 8am" and "works after I install things".
"""

from __future__ import annotations

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from .store import Store  # noqa: E402
from .worker import ALLOWED_DATASETS, Worker  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
GENE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,31}$")
KINDS = {"drug", "crispr", "cytokine", "clinical"}
MAX_CANDIDATES = 2000

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


class ValidationError(ValueError):
    pass


class Api:
    def __init__(self, store: Store, worker: Worker, runs_dir: Path) -> None:
        self.store = store
        self.worker = worker
        self.runs_dir = Path(runs_dir)

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        target = str(payload.get("target", "")).strip().upper()
        if not GENE_RE.match(target):
            raise ValidationError("target must be a gene symbol, e.g. GPNMB")

        direction = str(payload.get("direction", "up")).lower()
        if direction not in ("up", "down"):
            raise ValidationError("direction must be 'up' or 'down'")

        scorer = str(payload.get("scorer", "mock")).lower()
        if scorer not in ("mock", "cellgemma"):
            raise ValidationError("scorer must be 'mock' or 'cellgemma'")

        dataset = str(payload.get("dataset", "tahoe")).lower()
        if dataset not in ALLOWED_DATASETS:
            raise ValidationError(f"dataset must be one of {', '.join(ALLOWED_DATASETS)}")

        raw = payload.get("candidates")
        if not isinstance(raw, list) or not raw:
            raise ValidationError("candidates must be a non-empty list")
        if len(raw) > MAX_CANDIDATES:
            raise ValidationError(f"at most {MAX_CANDIDATES} candidates per screen")

        candidates = [_clean_candidate(item, index) for index, item in enumerate(raw)]
        ids = [c["id"] for c in candidates]
        if len(set(ids)) != len(ids):
            raise ValidationError("candidate ids must be unique")

        screen_id = self.store.create(
            target=target,
            direction=direction,
            dataset=dataset,
            scorer=scorer,
            candidates=candidates,
        )
        return {"id": screen_id, "status": "queued", "total": len(candidates)}

    def status(self, screen_id: str) -> dict[str, Any] | None:
        row = self.store.get(screen_id)
        if row is None:
            return None
        return {
            "id": row["id"],
            "target": row["target"],
            "direction": row["direction"],
            "dataset": row["dataset"],
            "scorer": row["scorer"],
            "data_source": "mock" if row["scorer"] == "mock" else "cellgemma",
            "status": row["status"],
            "phase": row["phase"],
            "done": row["done"],
            "total": row["total"],
            "error": row["error"],
            "created": row["created"],
            "candidate_count": len(row["candidates"]),
        }

    def results(self, screen_id: str) -> list[dict[str, Any]] | None:
        path = self.runs_dir / screen_id / "results.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def artifact(self, screen_id: str, name: str) -> Path | None:
        if name not in ("ranked.csv", "protocol.md"):
            return None
        path = self.runs_dir / screen_id / name
        return path if path.exists() else None


def _clean_candidate(item: Any, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValidationError(f"candidate #{index + 1} must be an object")
    cid = str(item.get("id") or f"c{index + 1}").strip()
    if not cid or len(cid) > 120:
        raise ValidationError(f"candidate #{index + 1} has a bad id")
    kind = str(item.get("kind") or "drug").lower()
    if kind not in KINDS:
        raise ValidationError(f"{cid}: kind must be one of {', '.join(sorted(KINDS))}")

    name = str(item.get("name") or cid).strip()
    smiles = (item.get("smiles") or "").strip() or None
    kg_sentence = (item.get("kg_sentence") or "").strip() or None
    raw_conc = item.get("concentration_uM")
    try:
        concentration = float(raw_conc) if raw_conc not in (None, "") else None
    except (TypeError, ValueError):
        raise ValidationError(f"{cid}: concentration_uM must be a number") from None

    if kind == "drug" and (not smiles or concentration is None):
        raise ValidationError(f"{cid}: drugs need smiles and concentration_uM")
    if kind in ("crispr", "cytokine") and not kg_sentence:
        raise ValidationError(f"{cid}: {kind} needs kg_sentence (from kg_sentences.json)")

    return {
        "id": cid,
        "kind": kind,
        "name": name,
        "smiles": smiles,
        "concentration_uM": concentration,
        "kg_sentence": kg_sentence,
    }


def make_handler(api: Api):
    class Handler(BaseHTTPRequestHandler):
        server_version = "cellgemma-lab/0.1"

        # ------------------------------------------------------------- routes

        def do_GET(self) -> None:  # noqa: N802
            parts = [p for p in urlparse(self.path).path.split("/") if p]

            if not parts:
                return self._static("index.html")

            if parts[0] == "static" and len(parts) >= 2:
                return self._static("/".join(parts[1:]))

            if parts == ["api", "health"]:
                return self._json(200, {"status": "ok"})

            if parts[:2] == ["api", "screens"]:
                if len(parts) == 2:
                    return self._json(200, {"screens": api.store.list()})
                screen_id = parts[2]
                if len(parts) == 3:
                    status = api.status(screen_id)
                    return self._json(200, status) if status else self._json(404, {"error": "unknown screen"})
                if len(parts) == 4 and parts[3] == "results":
                    rows = api.results(screen_id)
                    return self._json(200, {"results": rows}) if rows is not None else self._json(404, {"error": "no results yet"})
                if len(parts) == 4 and parts[3] in ("ranked.csv", "protocol.md"):
                    path = api.artifact(screen_id, parts[3])
                    return self._download(path, parts[3]) if path else self._json(404, {"error": "not ready"})

            return self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if parts != ["api", "screens"]:
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": "body must be JSON"})
            try:
                created = api.create(payload)
            except ValidationError as err:
                return self._json(400, {"error": str(err)})
            return self._json(201, created)

        # ------------------------------------------------------------ helpers

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _bytes(self, body: bytes, content_type: str, download: str | None = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def _download(self, path: Path, name: str) -> None:
            self._bytes(path.read_bytes(), CONTENT_TYPES.get(path.suffix, "application/octet-stream"), name)

        def _static(self, relative: str) -> None:
            relative = unquote(relative)
            if relative in ("", "/"):
                relative = "index.html"
            target = (STATIC_DIR / relative).resolve()
            if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                return self._json(403, {"error": "forbidden"})
            if not target.is_file():
                return self._json(404, {"error": "not found"})
            self._bytes(target.read_bytes(), CONTENT_TYPES.get(target.suffix, "application/octet-stream"))

        def log_message(self, fmt: str, *args: Any) -> None:
            return None

    return Handler


def build(host: str = "127.0.0.1", port: int = 8000, data_dir: str | Path = "runs"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(str(data_dir / "screens.db"))
    store.requeue_running()
    worker = Worker(store, data_dir)
    worker.start()
    api = Api(store, worker, data_dir)
    server = ThreadingHTTPServer((host, port), make_handler(api))
    server.daemon_threads = True
    return server, api, worker
