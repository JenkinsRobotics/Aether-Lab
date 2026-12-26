#!/usr/bin/env python3
"""Pack the built app into one zip that runs on its own, with no Aether Studio server:

    npm run build && python3 tools/package-standalone.py     ->  release/Aether-Lab-<version>-standalone.zip

The zip holds app/ (the built files), start.py and README.txt. start.py serves app/ on this computer only
(127.0.0.1), syncs student work into ~/Documents/Aether Lab Workspace, and opens the browser; it needs
Python 3 and nothing else.
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = '''#!/usr/bin/env python3
"""Start Aether Lab: python3 start.py   (Ctrl-C to stop).
Serves this folder's app/ on 127.0.0.1 only and auto-saves student progress & trained models into
~/Documents/Aether Lab Workspace (override with AETHER_STUDENT_WORKSPACE).
"""
import datetime
import http.server
import json
import os
import re
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5190
APP_DIR = Path(__file__).resolve().parent / "app"
WORKSPACE_DIR = Path(os.environ.get("AETHER_STUDENT_WORKSPACE") or (Path.home() / "Documents" / "Aether Lab Workspace")).resolve()
MAX_WORKSPACE_BYTES = 4 * 1024 * 1024
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
VALID_TASKS = {"2d-studio", "classify", "segment", "maze"}


def ensure_workspace_dirs() -> tuple[Path, Path]:
    models_dir = WORKSPACE_DIR / "models"
    portfolio_dir = WORKSPACE_DIR / "portfolio"
    models_dir.mkdir(parents=True, exist_ok=True)
    portfolio_dir.mkdir(parents=True, exist_ok=True)
    return models_dir, portfolio_dir


def is_valid_aethernet(data: object) -> bool:
    return (
        isinstance(data, dict)
        and data.get("format") == "aether-lab-json-v1"
        and isinstance(data.get("name"), str)
        and len(data["name"]) <= 200
        and isinstance(data.get("sizes"), list)
        and len(data["sizes"]) >= 2
        and all(isinstance(n, (int, float)) and not isinstance(n, bool) and n >= 1 for n in data["sizes"])
        and isinstance(data.get("layers"), list)
    )


def read_workspace_from_disk() -> dict:
    models_dir, _ = ensure_workspace_dirs()
    ws_file = WORKSPACE_DIR / "workspace.json"
    meta: dict = {}
    if ws_file.is_file():
        try:
            loaded = json.loads(ws_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}

    prof_raw = meta.get("profile") if isinstance(meta.get("profile"), dict) else {}
    profile = {
        "studentName": str(prof_raw.get("studentName") or "")[:200] if isinstance(prof_raw.get("studentName", ""), str) else "",
        "schoolOrClass": str(prof_raw.get("schoolOrClass") or "")[:200] if isinstance(prof_raw.get("schoolOrClass", ""), str) else "",
        "notes": str(prof_raw.get("notes") or "")[:50000] if isinstance(prof_raw.get("notes", ""), str) else "",
    }
    raw_passed = meta.get("passedLessons") if isinstance(meta.get("passedLessons"), list) else []
    passed_lessons = [pid for pid in raw_passed if isinstance(pid, str) and SAFE_ID_RE.match(pid)]

    index_by_id: dict[str, dict] = {}
    if isinstance(meta.get("modelsIndex"), list):
        for item in meta["modelsIndex"]:
            if isinstance(item, dict) and isinstance(item.get("id"), str) and SAFE_ID_RE.match(item["id"]):
                index_by_id[item["id"]] = item

    saved_models = []
    for entry in sorted(models_dir.glob("*.aethernet.json")):
        if not entry.is_file() or not entry.name.endswith(".aethernet.json"):
            continue
        mid = entry.name[: -len(".aethernet.json")]
        if not SAFE_ID_RE.match(mid):
            continue
        resolved = entry.resolve()
        if resolved.parent != models_dir.resolve():
            continue
        try:
            raw_model = json.loads(resolved.read_text(encoding="utf-8"))
            if not is_valid_aethernet(raw_model):
                continue
            indexed = index_by_id.get(mid, {})
            task = indexed.get("task") if indexed.get("task") in VALID_TASKS else "2d-studio"
            saved_at = indexed.get("savedAt")
            if not isinstance(saved_at, (int, float)) or isinstance(saved_at, bool):
                saved_at = int(resolved.stat().st_mtime * 1000)
            rec = {
                "id": mid,
                "savedAt": int(saved_at),
                "task": task,
                "data": raw_model,
            }
            if isinstance(indexed.get("dataset"), str) and SAFE_ID_RE.match(indexed["dataset"]):
                rec["dataset"] = indexed["dataset"]
            saved_models.append(rec)
        except Exception:
            continue

    saved_models.sort(key=lambda m: m["savedAt"], reverse=True)
    updated_at = meta.get("updatedAt")
    if not isinstance(updated_at, (int, float)) or isinstance(updated_at, bool):
        updated_at = int(time.time() * 1000)
    return {
        "format": "aether-student-workspace-v1",
        "workspacePath": str(WORKSPACE_DIR),
        "updatedAt": int(updated_at),
        "profile": profile,
        "passedLessons": passed_lessons,
        "savedModels": saved_models,
    }


def write_workspace_to_disk(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Workspace body must be a JSON object.")

    prof_in = payload.get("profile") if payload.get("profile") is not None else {}
    if not isinstance(prof_in, dict):
        raise ValueError("Invalid profile object.")
    for field in ("studentName", "schoolOrClass", "notes"):
        if field in prof_in and prof_in[field] is not None and not isinstance(prof_in[field], str):
            raise ValueError(f"Invalid {field}.")
    profile = {
        "studentName": (prof_in.get("studentName") or "")[:200],
        "schoolOrClass": (prof_in.get("schoolOrClass") or "")[:200],
        "notes": (prof_in.get("notes") or "")[:50000],
    }

    raw_passed = payload.get("passedLessons") if "passedLessons" in payload else []
    if not isinstance(raw_passed, list) or len(raw_passed) > 500 or not all(isinstance(x, str) and SAFE_ID_RE.match(x) for x in raw_passed):
        raise ValueError("Invalid passedLessons list.")
    passed_lessons = list(dict.fromkeys(raw_passed))

    raw_models = payload.get("savedModels") if "savedModels" in payload else []
    if not isinstance(raw_models, list) or len(raw_models) > 64:
        raise ValueError("Invalid savedModels list.")

    models_dir, portfolio_dir = ensure_workspace_dirs()
    models_root = models_dir.resolve()
    validated = []
    for m in raw_models:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not SAFE_ID_RE.match(m["id"]):
            raise ValueError("Invalid or unsafe model id.")
        target = (models_root / f"{m['id']}.aethernet.json").resolve()
        if target.parent != models_root:
            raise ValueError("Invalid model path.")
        if not is_valid_aethernet(m.get("data")):
            raise ValueError(f"Invalid AetherNet payload for {m['id']}.")
        task = m.get("task") if m.get("task") in VALID_TASKS else "2d-studio"
        dataset = m.get("dataset") if isinstance(m.get("dataset"), str) and SAFE_ID_RE.match(m["dataset"]) else None
        saved_at = m.get("savedAt")
        if not isinstance(saved_at, (int, float)) or isinstance(saved_at, bool):
            saved_at = int(time.time() * 1000)
        validated.append({
            "id": m["id"],
            "savedAt": int(saved_at),
            "task": task,
            "dataset": dataset,
            "data": m["data"],
            "target": target,
        })

    updated_at = int(time.time() * 1000)
    keep_names = {f"{m['id']}.aethernet.json" for m in validated}
    for m in validated:
        m["target"].write_text(json.dumps(m["data"], indent=2) + "\\n", encoding="utf-8")

    if "savedModels" in payload:
        for existing in models_root.glob("*.aethernet.json"):
            if existing.is_file() and existing.name not in keep_names and existing.resolve().parent == models_root:
                try:
                    existing.unlink()
                except OSError:
                    pass

    ws_doc = {
        "format": "aether-student-workspace-v1",
        "updatedAt": updated_at,
        "profile": profile,
        "passedLessons": passed_lessons,
        "modelsIndex": [
            {
                "id": m["id"],
                "savedAt": m["savedAt"],
                "task": m["task"],
                **({"dataset": m["dataset"]} if m["dataset"] else {}),
            }
            for m in validated
        ],
    }
    (WORKSPACE_DIR / "workspace.json").write_text(json.dumps(ws_doc, indent=2) + "\\n", encoding="utf-8")

    summary_doc = {
        "format": "aether-portfolio-summary-v1",
        "generatedAt": datetime.datetime.fromtimestamp(updated_at / 1000, tz=datetime.timezone.utc).isoformat(),
        "studentName": profile["studentName"],
        "schoolOrClass": profile["schoolOrClass"],
        "notes": profile["notes"],
        "passedCount": len(passed_lessons),
        "passedLessons": passed_lessons,
        "savedModelCount": len(validated),
        "models": [
            {
                "id": m["id"],
                "name": m["data"]["name"],
                "sizes": m["data"]["sizes"],
                "regime": m["data"].get("regime"),
                "activation": m["data"].get("activation"),
                "rule": m["data"].get("rule"),
                "epoch": m["data"].get("epoch"),
                "accuracy": m["data"].get("accuracy"),
                "loss": m["data"].get("loss"),
                "task": m["task"],
                **({"dataset": m["dataset"]} if m["dataset"] else {}),
                "savedAt": m["savedAt"],
            }
            for m in validated
        ],
    }
    if isinstance(payload.get("coursesSummary"), list):
        summary_doc["coursesSummary"] = payload["coursesSummary"][:32]
    (portfolio_dir / "progress-summary.json").write_text(json.dumps(summary_doc, indent=2) + "\\n", encoding="utf-8")

    return {
        "ok": True,
        "workspacePath": str(WORKSPACE_DIR),
        "savedModelsCount": len(validated),
        "passedCount": len(passed_lessons),
        "updatedAt": updated_at,
    }


class LabRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(APP_DIR), **kwargs)

    def _check_same_origin(self) -> bool:
        allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        host = (self.headers.get("Host") or "").strip()
        if host not in allowed_hosts or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._send_text(403, "Only local Aether Lab windows can access this server.")
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{h}" for h in allowed_hosts}:
            self._send_text(403, "Cross-origin request refused.")
            return False
        return True

    def _send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _pathname(self) -> str:
        return urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)

    def do_GET(self) -> None:
        if not self._check_same_origin():
            return
        path = self._pathname()
        if path == "/workspace-api/info":
            ensure_workspace_dirs()
            self._send_json(200, {"enabled": True, "workspacePath": str(WORKSPACE_DIR), "mode": "documents-folder"})
            return
        if path == "/workspace-api/workspace":
            self._send_json(200, read_workspace_from_disk())
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if not self._check_same_origin():
            return
        path = self._pathname()
        if path == "/workspace-api/info":
            ensure_workspace_dirs()
            self._send_json(200, {"enabled": True, "workspacePath": str(WORKSPACE_DIR), "mode": "documents-folder"})
            return
        if path == "/workspace-api/workspace":
            self._send_json(200, read_workspace_from_disk())
            return
        super().do_HEAD()

    def do_POST(self) -> None:
        if not self._check_same_origin():
            return
        path = self._pathname()
        if path != "/workspace-api/workspace":
            self._send_text(405, "Method not allowed.")
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_text(400, "Invalid Content-Length.")
            return
        if length > MAX_WORKSPACE_BYTES:
            self._send_text(413, "Payload too large.")
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_text(400, "Malformed JSON.")
            return
        try:
            result = write_workspace_to_disk(parsed)
        except ValueError as err:
            self._send_text(400, str(err))
            return
        self._send_json(200, result)


if __name__ == "__main__":
    ensure_workspace_dirs()
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), LabRequestHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("Aether Lab is running at", url, "- press Ctrl-C to stop")
        print("Student workspace folder:", WORKSPACE_DIR)
        if os.environ.get("AETHER_NO_BROWSER") != "1":
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
'''
README = """Aether Lab {version} - standalone

Start it:   python3 start.py          (then your browser opens http://127.0.0.1:5190/)
Other port: python3 start.py 8080
Stop it:    Ctrl-C

Student Workspace:
  When started with start.py (or the Desktop app), your lesson progress, lab notes, and trained
  neural networks (.aethernet.json) automatically sync to:
      ~/Documents/Aether Lab Workspace/
  You can also export/import portable .aether-workspace.json bundles for shared school computers.

Everything runs on your own computer; nothing is sent anywhere. app/ is plain static files, so any web server
can host it, from any folder.
"""

if __name__ == "__main__":
    version = json.loads((ROOT / "package.json").read_text())["version"]
    dist = ROOT / "dist"
    assert (dist / "index.html").exists(), "build first: npm run build"
    out = ROOT / "release" / f"Aether-Lab-{version}-standalone.zip"
    out.parent.mkdir(exist_ok=True)
    top = f"Aether-Lab-{version}"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dist.rglob("*")):
            if f.is_file():
                z.write(f, f"{top}/app/{f.relative_to(dist)}")
        z.writestr(f"{top}/start.py", START)
        z.write(ROOT / "LICENSE", f"{top}/LICENSE")
        # Notices for the shared artwork the build carries (the tool icon pack has its own licences).
        assets = ROOT / "node_modules/@aether/assets"
        for f in sorted([*assets.glob("licenses/*"), *assets.glob("icon-packs/*/ATTRIBUTION.md"), *assets.glob("icon-packs/*/LICENSE*")]):
            z.write(f, f"{top}/licenses/{f.relative_to(assets).as_posix().replace('/', '-')}")
        z.writestr(f"{top}/README.txt", README.format(version=version))
    print(f"-> {out}   {out.stat().st_size / 1e6:.1f} MB")
