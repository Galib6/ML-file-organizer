#!/usr/bin/env python3
"""
Web interface for file sorter: select folder, run organization, see progress.
"""
from __future__ import annotations

import threading
from flask import Flask, jsonify, request, send_from_directory
import os

# Import after Flask so --help works without loading torch/CLIP
from agent import organize_directory

app = Flask(__name__, static_folder="static", static_url_path="")

# Single job state (thread-safe)
_job = {
    "running": False,
    "current": 0,
    "total": 0,
    "file": "",
    "message": "",
    "result": None,
    "error": None,
}
_lock = threading.Lock()


def _progress_callback(current: int, total: int, filename: str) -> None:
    with _lock:
        _job["current"] = current
        _job["total"] = total
        _job["file"] = filename
        _job["message"] = f"Organizing… {current} / {total}"


def _run_organize(path: str, group_by_person: bool = False) -> None:
    global _job
    with _lock:
        _job["running"] = True
        _job["current"] = 0
        _job["total"] = 0
        _job["file"] = ""
        _job["message"] = "Starting…"
        _job["result"] = None
        _job["error"] = None
    try:
        result = organize_directory(path, dry_run=False, group_by_person=group_by_person, progress_callback=_progress_callback)
        with _lock:
            _job["result"] = result
            _job["message"] = "Done"
            if result.get("error"):
                _job["error"] = result["error"]
    except Exception as e:
        with _lock:
            _job["error"] = str(e)
            _job["message"] = "Error"
    finally:
        with _lock:
            _job["running"] = False


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/organize", methods=["POST"])
def api_organize():
    data = request.get_json() or {}
    path = (data.get("path") or "").strip()
    group_by_person = data.get("groupByPerson", False)
    if not path:
        return jsonify({"ok": False, "error": "Missing folder path"}), 400
    if not os.path.isdir(path):
        return jsonify({"ok": False, "error": f"Not a directory: {path}"}), 400
    with _lock:
        if _job["running"]:
            return jsonify({"ok": False, "error": "Job already running"}), 409
    thread = threading.Thread(target=_run_organize, args=(path, group_by_person))
    thread.start()
    return jsonify({"ok": True, "message": "Started"})


@app.route("/api/browse_folder", methods=["GET"])
def api_browse_folder():
    """List directories in the given path or user home."""
    parent = request.args.get("path", os.path.expanduser("~"))
    try:
        if not os.path.isdir(parent):
            parent = os.path.expanduser("~")
        dirs = []
        for entry in sorted(os.listdir(parent)):
            full_path = os.path.join(parent, entry)
            if os.path.isdir(full_path) and not entry.startswith("."):
                dirs.append({"name": entry, "path": full_path})
        return jsonify({"ok": True, "current": parent, "dirs": dirs})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Stop the current organization job."""
    with _lock:
        if _job["running"]:
            _job["error"] = "Stopped by user"
            _job["message"] = "Stopped"
            _job["running"] = False
            return jsonify({"ok": True, "message": "Stopped"})
        return jsonify({"ok": False, "error": "No job running"}), 400


@app.route("/api/status")
def api_status():
    with _lock:
        out = {
            "running": _job["running"],
            "current": _job["current"],
            "total": _job["total"],
            "file": _job["file"],
            "message": _job["message"],
        }
        if _job["result"] is not None:
            out["result"] = _job["result"]
        if _job["error"] is not None:
            out["error"] = _job["error"]
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
