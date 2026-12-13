"""Exercise the real local endpoints used by the import screen, with no model or key."""
import hashlib
from http.client import HTTPConnection
import io
import json
import threading
import zipfile

import sidecar
from project_train import ProjectTraining
from word_project import WordProjectTraining


def test_empty_lookup_and_both_training_kits(tmp_path, monkeypatch):
    monkeypatch.setattr(sidecar, "ROOT", tmp_path)
    runs = tmp_path / "work" / "project-runs"
    app = sidecar.Studio(
        configured=False,
        trainer=ProjectTraining(runs),
        word_trainer=WordProjectTraining(runs),
    )
    rows = [
        {"text": "I need to change my password.", "label": "account"},
        {"text": "Can you resend my invoice?", "label": "billing"},
        {"text": "Where is the parcel?", "label": "delivery"},
        {"text": "Please refund my purchase.", "label": "refund"},
        {"text": "The résumé editor crashes.", "label": "technical"},
    ]
    pairs = [[row["text"], row["label"]] for row in rows]
    data = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()
    fingerprint = hashlib.sha256(data).hexdigest()
    headers = {"Origin": "http://127.0.0.1:4173", "Content-Type": "application/json"}
    with sidecar.server(app, 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def call(route, payload=None):
            conn = HTTPConnection("127.0.0.1", http.server_port, timeout=5)
            try:
                if payload is None:
                    conn.request("GET", route, headers=headers)
                else:
                    conn.request("POST", route, json.dumps(payload).encode(), headers)
                response = conn.getresponse()
                assert response.status == 200, route
                return response.read()
            finally:
                conn.close()

        try:
            status = json.loads(call("/api/qwen"))
            assert status["classifierKit"] and status["wordKit"]
            assert not status["training"] and not status["wordTraining"]
            assert not json.loads(call("/api/topic/profile"))["connected"]
            lookup = call("/api/qwen/runs", {"fingerprint": fingerprint})
            assert json.loads(lookup) == {"models": []}
            for args, file in [({}, "pilot/recipe.yaml"), ({"recipe": "words"}, "words/recipe.yaml")]:
                body = {"rows": rows, "fingerprint": fingerprint, **args}
                blob = call("/api/qwen/kit", body)
                with zipfile.ZipFile(io.BytesIO(blob)) as kit:
                    assert file in kit.namelist()
                    project = json.loads(kit.read("project.json"))
                    assert project["fingerprint"] == fingerprint
                    assert project["rows"] == rows
        finally:
            http.shutdown()
            thread.join(timeout=3)
