import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest

def create_app(artifacts: Path = Path("artifacts")) -> FastAPI:
    summary = json.loads((artifacts / "summary.json").read_text(encoding="utf-8"))
    journal = artifacts / "notifications.jsonl"
    active = "normal"
    active_lock = Lock()
    journal_lock = Lock()
    registry = CollectorRegistry()
    f1 = Gauge("adult_model_f1", "F1 on the active labeled window", registry=registry)
    f1.set(summary[active]["f1"])

    app = FastAPI(title="Adult model monitoring")

    @app.get("/scenario")
    def current_scenario():
        with active_lock:
            return {"name": active, **summary[active]}

    @app.post("/scenario/{name}")
    def select_scenario(name: str):
        if name not in summary:
            raise HTTPException(status_code=404, detail="Unknown scenario")

        nonlocal active
        with active_lock:
            active = name
            f1.set(summary[name]["f1"])
        return {"name": name, **summary[name]}

    @app.get("/results")
    def results():
        return summary

    @app.get("/reports/{name}", response_class=FileResponse)
    def report(name: str):
        if name not in summary:
            raise HTTPException(status_code=404, detail="Unknown scenario")
        return FileResponse(artifacts / f"{name}.html", media_type="text/html")

    @app.get("/metrics", response_class=Response)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/alert-webhook", status_code=204)
    def receive_alert(message: dict):
        entry = {**message, "received_at": datetime.now(timezone.utc).isoformat()}
        with journal_lock, journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @app.get("/notifications")
    def notifications():
        with journal_lock:
            if not journal.exists():
                return []
            return [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]

    return app
