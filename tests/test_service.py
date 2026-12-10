import json

from fastapi.testclient import TestClient

from monitoring.service import create_app


def test_selecting_window_updates_exported_f1(tmp_path):
    summary = {"normal": {"f1": 0.75}, "degraded": {"f1": 0.25}}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    client = TestClient(create_app(tmp_path))

    assert "adult_model_f1 0.75" in client.get("/metrics").text
    assert client.post("/scenario/degraded").status_code == 200
    assert "adult_model_f1 0.25" in client.get("/metrics").text
    assert client.post("/scenario/missing").status_code == 404
    assert client.get("/scenario").json()["name"] == "degraded"


def test_notification_is_in_persistent_local_journal(tmp_path):
    (tmp_path / "summary.json").write_text('{"normal":{"f1":0.75}}', encoding="utf-8")
    client = TestClient(create_app(tmp_path))
    message = {"status": "firing", "alerts": [{"labels": {"alertname": "AdultModelF1Low"}}]}

    assert client.post("/alert-webhook", json=message).status_code == 204

    restarted = TestClient(create_app(tmp_path))
    entry = restarted.get("/notifications").json()[0]
    assert entry["status"] == "firing"
    assert entry["alerts"][0]["labels"]["alertname"] == "AdultModelF1Low"
    assert "received_at" in entry
