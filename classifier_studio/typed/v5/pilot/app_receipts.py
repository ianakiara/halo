"""Accept only complete receipts from pre-registered Studio exports. No user-controlled paths."""
from __future__ import annotations
import json,re
from pathlib import Path
from predict import BASE,PIN,REV,LABELS,digest,require,verify_adapter
from receipts import ROOT
ROOT=ROOT.parent
RUNS={"partner":("04fe38c2bbe0d4accb99","a2f79528594c8455d96bfa8baa344cb27105155eb11c81fae25a97237b15e06f"),
      "trace_run":("19e7358526854cc61070","0b9a81e57c4b6ace94124fcd8ee68bcb388e9bc4166c134339c86ada7e0f6da4")}
EXPORTED={"reviewed22":"c8b51f5cfee41fbce3d8b0cd63cb6915b8956a173a38e9f9d31b0216b73331dc",
          "direct":"a53eb3a184b17780e769eb838c7de07b06b31b0cc16af755ce43106024ae316e",
          "practice":"67b46d81e2d509828e42f80617aaf74d17e8982134a51ad1c858db77c1416534"}
def location(name):
    return ROOT/name/"returned"/RUNS[name][0]
def adapter(k):
    return location("partner")/"adapter" if k=="reviewed22" else location("trace_run")/k
def load(f):
    return json.loads(f.read_text())
def check(name):
    job,tar=RUNS[name]
    base=ROOT/name
    folder=location(name)
    require(digest(base/"jobs"/job/"studio.tar")==tar,"Unexpected job archive")
    verified=set()
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        m=re.fullmatch(r"([0-9a-f]{64})  \./([a-zA-Z0-9./_-]+)",line)
        require(m,"Invalid file list")
        path=folder/m[2]
        require(path.resolve().is_relative_to(folder.resolve()) and not path.is_symlink() and
            path not in verified and path.is_file() and digest(path)==m[1],"Corrupt receipt")
        verified.add(path)
    def ok(path):
        require(path in verified,"Missing digest")
        return path
    require(ok(folder/"jobid.txt").read_text().strip()==job and
            ok(folder/"progress.tsv").read_text().strip().endswith("\tfinished"),"Incomplete job")
    result=load(ok(folder/"result.json"))
    n=60 if name=="partner" else 15
    require(result["model"]==BASE and result["revision"]==REV and result["halo"]==PIN and
            result["seed"]==17 and result["n"]==n and result["steps"]==70,"Wrong protocol")
    test=load(base/"package"/("check.json" if name=="partner" else "test.json"))
    if name=="partner":
        require(test==load(ROOT/"pilot/case.json")["check"] and result["developmentOnly"] and result["train"]==22
                and result["fingerprint"]==EXPORTED["reviewed22"],"Wrong development set")
    else:
        split=load(ROOT/"work/support-requests-01/split.json")
        require(split["report"]["binding"]=="578274d6" and result["synthetic"] and test==[
            dict(text=x["text"],label=x["label"]) for x in split["project"]["check"]],"Import split changed")
    counts={}
    for key in (["base","reviewed"] if name=="partner" else ["base","direct","practice"]):
        results=result[key] if name=="partner" else [result[key]]
        if name=="partner":require([r["seed"] for r in results]==[17,29,43],"Missing repeats")
        for s in results:
            p=s["predictions"]
            require(len(p)==len(test)==n and set(p)<=set(LABELS) and
                sum(a==b["label"] for a,b in zip(p,test))==s["correct"],"Wrong result")
        counts[key]=[r["correct"] for r in results]
    data={}
    for key,k in ([("reviewed22","reviewed")] if name=="partner" else [("direct","direct"),("practice","practice")]):
        path=adapter(key)
        rec=load(ok((folder if name=="partner" else path)/"receipt.json"))
        size={"reviewed22":22,"direct":44,"practice":46}[key]
        require(rec["fingerprint"]==EXPORTED[key] and rec["halo"]==PIN and rec["model"]==BASE and
                rec["revision"]==REV and rec["n"]==size and rec["steps"]==70 and rec["seed"]==17
                and rec["labels"]==LABELS,"Project receipt mismatch")
        for file in ["adapter_model.safetensors","adapter_config.json"]:
            require(digest(ok(path/file))==rec["files"][file],"Wrong adapter digest")
        verify_adapter(path,LABELS)
        title={"reviewed22":"20 labels + 2 reviewed drafts","direct":"44 imported tasks","practice":"44 imported + 2 reviewed"}[key]
        data[key]=dict(id=key,title=title,n=n,correct=counts[k][0],development=True,fingerprint=EXPORTED[key],
            sha=rec["files"]["adapter_model.safetensors"],config=rec["files"]["adapter_config.json"],labels=LABELS)
    return data,dict(counts=counts,n=n,device=result["device"],seconds=int(ok(folder/"wall_seconds.txt").read_text()),
                     receipt=digest(folder/"SHA256SUMS"))
