"""Loopback Studio service. The only outbound operation is an explicitly authorized fictional batch."""
from __future__ import annotations
import argparse, contextlib, hashlib, json, os, re, secrets, sys, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# providers.chat captures and clears its environment setting as the module loads.
CONFIGURED = bool(os.environ.get("OPENROUTER_API_KEY"))
from topic_generation import Ledger, TopicGenerator, Profile
from providers import strict_json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"pilot"))
from predict import BASE, LABELS, Classifier, digest, verified_model, require, offline
from receipts import JOBS, OUT, returns, summary
import app_receipts
from words import word_receipts as words
DEMO="11ec97a80dc09ba6143c"
ORIGINS=("http://127.0.0.1:4173","http://localhost:4173")

def dataset_hash(rows):
    raw=json.dumps([[r["text"],r["label"]] for r in rows],ensure_ascii=False,separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()

def read(token):
    return json.loads(token.read_text())

class Studio:
    def __init__(self,book=None,profile=None,trainer=None,*,configured=CONFIGURED,stock=None,base=None,word_trainer=None):
        self.writer=TopicGenerator(book or Ledger(),profile or Profile())
        self.configured=configured
        self.trainer=trainer
        self.word_trainer=word_trainer
        self.stock=stock or ROOT/"work/stock"
        self.base=base or ROOT/"work/qwen-base"
        self.jobs={}
        self.job_lock=threading.Lock()
        self.work_lock=threading.Lock()
        self.model=None
        self.model_id=None
        self.snapshot=None
        self.cached=None
        self.running=None
        self.writer_model=None

    def _generate(self,job,request):
        try:
            result=self.writer.generate(request)
            result={**result,"batch":result["id"],"id":job}
        except Exception:
            result=dict(id=job,status="stopped",reason="Writer interrupted. Check remaining calls before retrying.",
                rows=[],withheld={},calls=0,usd=0)
        with self.job_lock:
            self.jobs[job]=result
            self.running=None

    def write(self,body):
        require(self.configured,"OpenRouter isn’t connected")
        with self.job_lock:
            require(self.running is None,"A writing session is already running")
            self.writer.check_budget(body)
            job=secrets.token_hex(16)
            self.running=job
            self.jobs[job]=dict(id=job,status="running")
            if len(self.jobs)>25: self.jobs.pop(next(iter(self.jobs)))
            threading.Thread(target=self._generate,args=(job,body),daemon=True).start()
            return self.jobs[job]

    def models(self):
        # Only the prespecified first seed is ever displayed for interactive use.
        folders=[OUT/job for job in JOBS.values()]+[app_receipts.location(n) for n in app_receipts.RUNS]+[words.FOLDER]
        marks=tuple((f.stat().st_size,f.stat().st_mtime_ns) if f.is_file() else None
                    for folder in folders for f in [folder/"SHA256SUMS"])
        cache=self.cached
        if cache and cache[0]==marks:return cache[1:]
        # A bad or partially copied receipt cannot enable that model, or disable an unrelated one.
        incomplete=[]
        invalid=(ValueError,KeyError,TypeError,IndexError,OSError,RuntimeError)
        try:
            records=returns()
            evidence=summary(records) if records else {}
        except invalid:
            records=[]
            incomplete.append("60-chat comparison")
            evidence={}
        evidence["unverified"]=incomplete
        result={}
        if (words.FOLDER/"SHA256SUMS").is_file():
            try:
                known,score=words.check()
                result.update({k:dict(v,recipe="words") for k,v in known.items()})
                evidence["words"]=score
            except invalid:
                incomplete.append("tag word training")
        for key in app_receipts.RUNS:
            if (app_receipts.location(key)/"SHA256SUMS").is_file():
                try:
                    known,score=app_receipts.check(key)
                except invalid:
                    incomplete.append("22-chat export" if key=="partner" else "imported decisions")
                    continue
                result.update({k:dict(v,recipe="classifier") for k,v in known.items()})
                evidence[key]=score
        trial=next((r for r in records if r["seed"]==17),None)
        if trial:
            samples=read(ROOT/"pilot/case.json")
            for key,fields,name in [
                ("studio70",["start","extra"],"20 labels + 50 practice chats"),
                ("starter20",["start"],"20 starter labels"),
                ("direct30",["start","more"],"30 direct labels")]:
                s=trial["arms"][key]
                result[key]=dict(id=key,recipe="classifier",title=name,n=60,correct=s["correct"],development=True,
                    fingerprint=dataset_hash(sum((samples[k] for k in fields),[])),
                    sha=s["adapterSHA256"],config=s["configSHA256"],labels=LABELS)
        early=ROOT/"work/returned"/DEMO/"adapter"
        if early.is_dir():
            result["pilot"]=dict(id="pilot",recipe="classifier",title="Earlier 80-chat pilot",n=10,correct=3,development=False,
                fingerprint=None,sha="cdc05f7677292ccfa582d8d0f1d09fd98f8d794575cd2c017dce7ea0c704ae49",
                config="7fd90fe3f23693d2d3f4a20849b12f843c4ec099dec55496d77e892d28b4b181",labels=LABELS)
        if not incomplete: self.cached=(marks,result,evidence)
        return result,evidence

    def infer(self,request):
        require(set(request)=={"model","text"} and isinstance(request["model"],str),"Choose an installed adapter.")
        mid=request["model"]
        text=request["text"]
        require(isinstance(text,str) and 1<=len(text.strip())<=6000,"Use one conversation, up to 6,000 characters.")
        require(self.work_lock.acquire(timeout=5),"Qwen is busy. Try again in a few seconds.")
        try:
            fingerprint=None
            personal=re.fullmatch(r"(word-)?([a-f0-9]{32})",mid)
            if personal:
                use_words=bool(personal[1])
                trainer=self.word_trainer if use_words else self.trainer
                require(trainer is not None,"This training mode is unavailable.")
                path,labels,fingerprint=trainer.resolve(personal[2])
                sha=digest(path/"adapter_model.safetensors")
            else:
                info=self.models()[0].get(mid)
                require(info,"Choose an installed adapter.")
                use_words=info["recipe"]=="words"
                labels=info["labels"]
                fingerprint=info["fingerprint"]
                if use_words:path=words.FOLDER/mid[4:]
                elif mid in app_receipts.EXPORTED: path=app_receipts.adapter(mid)
                elif mid=="pilot": path=ROOT/"work/returned"/DEMO/"adapter"
                else: path=OUT/JOBS[17]/mid
                sha=info["sha"]
                if self.model_id!=mid:
                    require(digest(path/"adapter_config.json")==info["config"] and
                        digest(path/"adapter_model.safetensors")==sha,"The saved adapter changed.")
            if not self.snapshot:
                self.snapshot=verified_model(self.base)
            if self.model_id!=mid or not self.model:
                offline()
                import torch
                torch.set_num_threads(3)
                self.model=self.writer_model=None
                if use_words:
                    from words.words_model import WordModel
                    self.model=WordModel(path,device="cpu",source=self.snapshot,labels=labels)
                else:
                    self.model=Classifier(self.stock,path,device="cpu",source=self.snapshot,labels=labels)
                self.model_id=mid
            ranked=self.model.classify([text.strip()])[0]
            return dict(model=mid,base=BASE,ranking=ranked,adapterSHA256=sha,fingerprint=fingerprint)
        finally:
            self.work_lock.release()

    def variation(self,body):
        from local_writer import LocalWriter
        require(set(body)=={"text","label"},"Choose a single approved training example.")
        require(self.work_lock.acquire(timeout=5),"Qwen is busy. Please try again.")
        try:
            if not self.snapshot:self.snapshot=verified_model(self.base)
            if self.writer_model is None:
                self.model=self.model_id=None
                offline()
                self.writer_model=LocalWriter(self.snapshot)
            return dict(text=self.writer_model.draft(body["text"],body["label"]),model=BASE)
        finally:
            self.work_lock.release()

    def api(self,method,path,body):
        if method=="GET":
            if path=="/api/health":
                return dict(studio="few-labels",version=1)
            if path=="/api/topic/profile":
                balance=self.writer.book.balance()
                # A usable draft needs one writer and at least one independent judge.
                # This preview changes neither the ledger nor the per-request checks.
                routes=self.writer.profile.models.values()
                least=min((a["cents"]+b["cents"] for a in routes for b in routes
                           if a["family"]!=b["family"]),default=None)
                chat=balance["remaining"]["chat"]
                usd=balance["limit"]-balance["usd"]
                busy=bool(self.running)
                ready=(self.configured and not balance["blocked"] and not busy
                       and chat>=2 and least is not None and usd+1e-9>=least/100)
                return dict(profile=self.writer.profile.public,
                    remaining=dict(chat=chat,usd=round(usd,9)),
                    ready=bool(ready),connected=bool(self.configured),
                    blocked=bool(balance["blocked"]),busy=busy)
            match=re.fullmatch(r"/api/topic/jobs/([0-9a-f]{32})",path)
            if match:
                with self.job_lock:
                    require(match[1] in self.jobs, "Batch unavailable. The local writer may have restarted.")
                    return self.jobs[match[1]]
            if path=="/api/qwen":
                models,evidence=self.models()
                return dict(base=BASE,models=list(models.values()),evidence=evidence,
                    classifierKit=self.trainer is not None,
                    wordKit=self.word_trainer is not None,wordTraining=bool(self.word_trainer and self.word_trainer.ready),
                    available=(self.base/"model.safetensors").is_file(),training=bool(self.trainer and self.trainer.ready))
            match=re.fullmatch(r"/api/qwen/training/(word-)?([0-9a-f]{32})",path)
            if match:
                trainer=self.word_trainer if match[1] else self.trainer
                require(trainer is not None,"This training mode is unavailable.")
                state=trainer.status(match[2])
                require(state["id"]==match[2],"Mismatched local run.")
                return dict(state,id=(match[1] or "")+state["id"],recipe="words" if match[1] else "classifier")
        elif method=="POST":
            require(isinstance(body,dict),"Use a JSON object.")
            if path=="/api/topic/estimate": return self.writer.estimate(body)
            if path=="/api/topic/generate": return self.write(body)
            if path=="/api/qwen/draft":return self.variation(body)
            if path=="/api/qwen/runs":
                from restore_run import matched
                require(set(body)=={"fingerprint"} and isinstance(body["fingerprint"],str) and
                        re.fullmatch("[a-f0-9]{64}",body["fingerprint"]),"Select a saved training set.")
                return dict(models=matched(ROOT/"work/project-runs",body["fingerprint"]))
            if path=="/api/qwen/predict": return self.infer(body)
            if path in ["/api/qwen/kit","/api/qwen/train"]:
                use_words=body.get("recipe")=="words"
                allowed={"rows","fingerprint","recipe"} if use_words else {"rows","fingerprint"}
                require(set(body)==allowed,"Only selected training rows may enter this step.")
                trainer=self.word_trainer if use_words else self.trainer
                require(trainer is not None,"This training mode is unavailable.")
                if path.endswith("/kit"):return trainer.kit(body["rows"],body["fingerprint"])
                require(trainer.ready,"This computer has no dedicated Halo GPU configured.")
                started=trainer.start(body["rows"],body["fingerprint"])
                return dict(started,id=("word-" if use_words else "")+started["id"],recipe="words" if use_words else "classifier")
        raise KeyError("Unknown Studio endpoint")

class LocalHandler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,status,result):
        blob=isinstance(result,bytes)
        response=result if blob else json.dumps(result,allow_nan=False,separators=(",",":")).encode()
        self.send_response(status)
        origin=self.headers.get("Origin")
        if origin in ORIGINS:
            self.send_header("Access-Control-Allow-Origin",origin)
            self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers","Content-Type")
        self.send_header("Cache-Control","no-store")
        self.send_header("Vary","Origin")
        self.send_header("Content-Type","application/zip" if blob else "application/json")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Length",str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def dispatch(self):
        self.connection.settimeout(15)
        token=self.headers.get("Origin")
        valid=self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"}
        if not valid or (token not in ORIGINS and (token or self.command!="GET")):
            return self.reply(403,dict(error="Open the local Studio on port 4173."))
        if self.command=="OPTIONS":return self.reply(200,{})
        try:
            body=None
            if self.command=="POST":
                if self.headers.get_content_type()!="application/json" or "Transfer-Encoding" in self.headers:
                    return self.reply(415,dict(error="Use JSON."))
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=2_000_000:
                    return self.reply(413,dict(error="Use a smaller request."))
                body=strict_json(self.rfile.read(size).decode("utf-8"))
            result=self.server.studio.api(self.command,self.path,body)
        except (KeyError,TypeError,UnicodeError,json.JSONDecodeError,RecursionError):
            return self.reply(400,dict(error="Check your Studio request and try again."))
        except ValueError as exc:
            reason=str(exc)
            if len(reason)>150 or "/" in reason or "\n" in reason: reason="Review the input and adapter settings."
            return self.reply(422,dict(error=reason))
        except Exception:
            return self.reply(503,dict(error="Couldn’t complete this step locally. Check the model files and restart Studio."))
        return self.reply(200,result)
    do_OPTIONS=do_GET=do_POST=dispatch

def server(app,port=8788):
    http=ThreadingHTTPServer(("127.0.0.1",port),LocalHandler)
    http.studio=app
    return http

def main():
    from project_train import ProjectTraining
    from word_project import WordProjectTraining
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",type=Path)
    ap.add_argument("--local-halo",type=Path)
    ap.add_argument("--base",type=Path,default=ROOT/"work/qwen-base")
    args=ap.parse_args()
    if not args.base.is_dir() and args.local_halo:
        from huggingface_hub import snapshot_download
        from predict import REV
        args.base=Path(snapshot_download(BASE,revision=REV,local_files_only=True,token=False))
    application=Studio(profile=Profile(args.models),trainer=ProjectTraining(ROOT/"work/project-runs",args.local_halo),
                       word_trainer=WordProjectTraining(ROOT/"work/project-runs",args.local_halo),
                       stock=args.local_halo,base=args.base)
    with server(application) as http:
        print("Studio · Qwen3-0.6B · 127.0.0.1:8788",flush=True)
        http.serve_forever()

if __name__=="__main__": main()
