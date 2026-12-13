"""Offline acceptance checks for the loopback support service."""
import json, threading
from http.client import HTTPConnection
import pytest
import sidecar
from local_writer import message, review

SOURCE="I am waiting for the return to be credited to my card. Any news?"
DRAFT="When can I expect the store to send the refund?"

def test_local_parse_before_screen():
    raw=json.dumps(dict(category="refund",example=DRAFT))
    assert review(SOURCE,message(raw,"refund"))==DRAFT
    assert review(SOURCE,message(DRAFT,"refund"))==DRAFT
    for bad in (raw.replace("refund","delivery"), SOURCE, "Check my address before processing that refund",
                raw[:-1]+',"example":"a duplicate key here"}',raw[:-1]+',"extra":4}',raw[:24],
                "Here is another example of a reply", "Email me at example@example.com with your response"):
        with pytest.raises(ValueError):review(SOURCE,message(bad,"refund"))

def test_read_only_and_training_boundary(monkeypatch):
    class Balance:
        def balance(self):
            return dict(remaining=dict(chat=1),limit=1,usd=.046,blocked=False)
    app=sidecar.Studio(book=Balance(),configured=False,trainer=object())
    def fail(*args):pytest.fail("Unexpected provider call")
    monkeypatch.setattr(app.writer,"generate",fail)
    assert app.api("GET","/api/topic/profile",None)["remaining"]["chat"]==1
    with pytest.raises(ValueError):app.api("POST","/api/topic/generate",{})
    for endpoint in ["kit","train"]:
        with pytest.raises(ValueError):
            app.api("POST","/api/qwen/"+endpoint,{"rows":[],"fingerprint":"test","check":[]})
    with pytest.raises(ValueError):
        app.api("POST","/api/qwen/draft",{"text":SOURCE,"label":"refund","check":[]})
    assert not app.jobs

def test_profile_requires_an_affordable_writer_and_independent_judge():
    class Balance:
        active=dict(remaining=dict(chat=1),limit=1,usd=.046,blocked=False)
        def balance(self):return self.active
    class Profile:
        models={"one":{"family":"a","cents":1},"same":{"family":"a","cents":1},
                "other":{"family":"b","cents":4}}
        public={"models":list(models.values())}
    book=Balance()
    app=sidecar.Studio(book=book,profile=Profile(),configured=True)
    profile=lambda:app.api("GET","/api/topic/profile",None)
    assert profile()["connected"] and not profile()["ready"]
    book.active.update(remaining=dict(chat=2),usd=.96)
    assert not profile()["ready"]
    book.active["usd"]=.95
    assert profile()["ready"]
    app.running="pending"
    assert profile()["busy"] and not profile()["ready"]
    app.running=None
    book.active["blocked"]=True
    assert profile()["blocked"] and not profile()["ready"]
    assert not app.jobs

def test_kit_and_recipe_metadata(monkeypatch):
    class Trainer:
        ready=False
        def status(self,ident):return dict(id=ident,status="finished")
    app=sidecar.Studio(configured=False,trainer=Trainer(),word_trainer=Trainer())
    monkeypatch.setattr(app,"models",lambda:({},{}))
    status=app.api("GET","/api/qwen",None)
    assert status["wordKit"] and status["classifierKit"]
    assert not status["training"] and not status["wordTraining"]
    for prefix,recipe in [("word-","words"),("","classifier")]:
        ident=prefix+"a"*32
        data=app.api("GET","/api/qwen/training/"+ident,None)
        assert data["id"]==ident and data["recipe"]==recipe

def test_incomplete_independent_run(monkeypatch,tmp_path):
    app=sidecar.Studio(configured=False)
    monkeypatch.setattr(sidecar,"returns",lambda:[])
    monkeypatch.setattr(sidecar.app_receipts,"location",lambda name:tmp_path/name)
    for k in sidecar.app_receipts.RUNS:
        (tmp_path/k).mkdir()
        (tmp_path/k/"SHA256SUMS").write_text("test")
    def check(name):
        if name=="partner":raise ValueError("hash mismatch")
        return dict(direct={"id":"direct"}),{"n":15}
    monkeypatch.setattr(sidecar.app_receipts,"check",check)
    models,evidence=app.models()
    assert "reviewed22" not in models and "direct" in models
    assert models["direct"]["recipe"]=="classifier"
    assert evidence["unverified"]==["22-chat export"]

def test_loopback_only():
    class App:
        def api(self,method,path,body):
            assert method=="GET" and body is None
            return {"studio":"few-labels"}
    with sidecar.server(App(),0) as http:
        worker=threading.Thread(target=http.serve_forever,daemon=True)
        worker.start()
        try:
            def status(method="POST",**extra):
                conn=HTTPConnection("127.0.0.1",http.server_port,timeout=3)
                conn.request(method,"/api/health",headers=extra)
                response=conn.getresponse()
                response.read()
                conn.close()
                return response.status
            assert status("GET")==200
            assert status()==403
            assert status(Origin="https://unrelated.invalid")==403
            assert status(Origin=sidecar.ORIGINS[0],Host="unrelated.invalid")==403
            assert status(Origin=sidecar.ORIGINS[0])==415
            assert status("OPTIONS",Origin=sidecar.ORIGINS[0])==200
        finally:
            http.shutdown()
            worker.join(3)
