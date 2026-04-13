"""Flask web app to drive the GovDeals scraper + LLM price estimation.

Run:  python app.py
Then open http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from scraper import ScrapeProgress, fetch_categories, scrape

APP_DIR = Path(__file__).parent
OUTPUT_DIR = APP_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)

_job_lock = threading.Lock()
_current_job: "Job | None" = None


def _snapshot(p: ScrapeProgress) -> dict:
    """Convert progress to a small dict safe to send on SSE (no rows)."""
    d = asdict(p)
    d.pop("rows", None)
    return d


class Job:
    def __init__(
        self,
        *,
        zipcode: str,
        radius: str,
        business_id: str,
        restrict: bool,
        categories: list[str] | None,
        llm_provider: str | None,
        llm_api_key: str | None,
        llm_model: str | None,
    ) -> None:
        self.zipcode = zipcode
        self.radius = radius
        self.business_id = business_id
        self.restrict = restrict
        self.categories = categories
        self.llm_provider = llm_provider
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model
        self.events: queue.Queue = queue.Queue()
        self.latest: ScrapeProgress = ScrapeProgress()
        self.thread: threading.Thread | None = None
        safe_zip = "".join(c for c in zipcode if c.isalnum()) or "all"
        ts = time.strftime("%Y%m%d-%H%M%S")
        self.filename = f"govdeals_{business_id}_{safe_zip}_r{radius}_{ts}.csv"
        self.output_path = OUTPUT_DIR / self.filename

    def on_progress(self, p: ScrapeProgress) -> None:
        self.latest = p
        self.events.put(_snapshot(p))

    def run(self) -> None:
        try:
            scrape(
                zipcode=self.zipcode,
                radius=self.radius,
                business_id=self.business_id,
                restrict_to_business=self.restrict,
                categories=self.categories,
                output_path=self.output_path,
                progress_cb=self.on_progress,
                llm_provider=self.llm_provider,
                llm_api_key=self.llm_api_key,
                llm_model=self.llm_model,
            )
        except Exception as exc:  # noqa: BLE001
            p = ScrapeProgress(status="error", message=f"{type(exc).__name__}: {exc}")
            self.latest = p
            self.events.put(_snapshot(p))
        finally:
            self.events.put({"_sentinel": True})


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.post("/categories")
def categories():
    zipcode = (request.form.get("zipcode") or "90025").strip()
    radius = (request.form.get("radius") or "25").strip()
    business_id = (request.form.get("business_id") or "GD").strip().upper()
    try:
        data = fetch_categories(zipcode=zipcode, radius=radius, business_id=business_id)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 502
    return jsonify({"ok": True, **data})


@app.post("/start")
def start():
    global _current_job
    data = request.get_json(silent=True) or {}
    zipcode = str(data.get("zipcode") or "90025").strip()
    radius = str(data.get("radius") or "25").strip()
    business_id = str(data.get("business_id") or "GD").strip().upper()
    restrict = bool(data.get("restrict", True))
    raw_cats = data.get("categories") or []
    selected_categories = [str(c) for c in raw_cats if str(c).strip()] or None

    llm_enabled = bool(data.get("llm_enabled", False))
    provider = str(data.get("llm_provider") or "claude").strip().lower()
    api_key = str(data.get("llm_api_key") or "").strip()
    llm_model = (str(data.get("llm_model") or "").strip()) or None

    if llm_enabled and not api_key:
        return jsonify({"ok": False, "error": "Enter an API key or disable price estimation."}), 400
    if llm_enabled and provider not in ("claude", "cohere"):
        return jsonify({"ok": False, "error": "Provider must be 'claude' or 'cohere'."}), 400

    with _job_lock:
        if _current_job is not None and _current_job.thread and _current_job.thread.is_alive():
            return jsonify({"ok": False, "error": "A scrape is already running."}), 409
        job = Job(
            zipcode=zipcode,
            radius=radius,
            business_id=business_id,
            restrict=restrict,
            categories=selected_categories,
            llm_provider=provider if llm_enabled else None,
            llm_api_key=api_key if llm_enabled else None,
            llm_model=llm_model if llm_enabled else None,
        )
        job.thread = threading.Thread(target=job.run, daemon=True)
        job.thread.start()
        _current_job = job

    return jsonify({"ok": True, "filename": job.filename, "llm": llm_enabled})


@app.route("/events")
def events():
    job = _current_job
    if job is None:
        return Response("event: error\ndata: no job running\n\n", mimetype="text/event-stream")

    def stream():
        yield f"data: {json.dumps(_snapshot(job.latest))}\n\n"
        while True:
            try:
                ev = job.events.get(timeout=30)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if isinstance(ev, dict) and ev.get("_sentinel"):
                yield "event: done\ndata: {}\n\n"
                return
            yield f"data: {json.dumps(ev)}\n\n"

    return Response(stream(), mimetype="text/event-stream")


@app.route("/status")
def status():
    if _current_job is None:
        return jsonify({"status": "idle"})
    return jsonify(_snapshot(_current_job.latest) | {"filename": _current_job.filename})


@app.route("/results")
def results():
    if _current_job is None:
        return jsonify({"rows": [], "filename": None})
    return jsonify(
        {
            "rows": _current_job.latest.rows or [],
            "filename": _current_job.filename,
            "status": _current_job.latest.status,
        }
    )


@app.route("/download/<path:name>")
def download(name: str):
    return send_from_directory(OUTPUT_DIR, name, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
