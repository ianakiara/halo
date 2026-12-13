"""Read and validate only returned training receipts. Reject partial, stale or mismatched evidence."""
from pathlib import Path
import json, re, statistics, sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import metrics, data, DATA, SEEDS
from predict import digest, verify_adapter, LABELS, PIN, BASE, REV, require

JOBS={17:"6fb6c29ed0949ff22caa",29:"354480986848931a0dd5",43:"a075eaf485fe62988a2a"}
SIZES={"starter20":20,"studio70":70,"direct30":30}
TAR="e67dd92e7f0c2b7de4c07b6459871e49f73341426c3c91e75487d981f611117a"
OUT=ROOT/"returned"

def verify(folder,seed):
    job=JOBS[seed]
    require(folder.name==job and folder.resolve().parent==OUT.resolve(),"Unexpected return")
    require(digest(ROOT/"jobs"/job/"studio.tar")==TAR,"Job changed")
    hashes={}
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        hit=re.fullmatch(r"([a-f0-9]{64})  \./([a-zA-Z0-9./_-]+)",line)
        require(hit is not None,"Invalid file hash")
        sha,rel=hit.groups()
        f=folder/rel
        require(rel not in hashes and f.resolve().is_relative_to(folder.resolve()) and
                not f.is_symlink() and sha==digest(f),"Altered result")
        hashes[rel]=sha
    expected={"jobid.txt","result.json","preflight.json","wall_seconds.txt","progress.tsv"}
    expected.update(f"{k}/{name}" for k in SIZES for name in
        ("adapter_config.json","adapter_model.safetensors","score.json","training.log"))
    require(expected<=set(hashes),"Incomplete return")
    require((folder/"jobid.txt").read_text().strip()==job and
        (folder/"progress.tsv").read_text().strip().endswith("\tfinished"),"Unfinished job")
    record=json.loads((folder/"result.json").read_text())
    require(record["status"]=="finished" and record["training"] is True and record["developmentOnly"] is True
        and record["model"]==BASE and record["halo"]==PIN and record["revision"]==REV and record["seed"]==seed
        and record["sizes"]==SIZES and record["steps"]==70 and record["batch"]==2 and record["heldOut"]==60
        and record["inputSHA256"]==DATA and set(record["arms"])=={"base",*SIZES},"Protocol drift")
    test=data()["check"]
    for key,s in record["arms"].items():
        m=metrics(test,s["predictions"])
        require(all(s[k]==v for k,v in m.items()),"Prediction counts differ")
        if key!="base":
            require(s==json.loads((folder/key/"score.json").read_text()) and
                hashes[key+"/adapter_model.safetensors"]==s["adapterSHA256"] and
                hashes[key+"/adapter_config.json"]==s["configSHA256"],"Wrong adapter")
            verify_adapter(folder/key,LABELS)
    record.update(receipt=digest(folder/"SHA256SUMS"),job=job,wall=int((folder/"wall_seconds.txt").read_text()))
    return record

def returns():
    result=[]
    for seed,jid in JOBS.items():
        if (OUT/jid/"SHA256SUMS").is_file():
            result.append(verify(OUT/jid,seed))
    return result

def summary(records):
    rows=data()["check"]
    output=dict(developmentOnly=True,n=len(rows),runs=[],paired={})
    for r in records:
        output["runs"].append(dict(seed=r["seed"],hardware=r["hardware"],seconds=r["wall"],
            receipt=r["receipt"],correct={k:v["correct"] for k,v in r["arms"].items()},
            byTopic={k:v["byTopic"] for k,v in r["arms"].items()}))
    if [r["seed"] for r in records]==SEEDS:
        import numpy as np
        output["means"]={name:statistics.mean(r["arms"][name]["correct"] for r in records)
                         for name in ["base",*SIZES]}
        def correct(name):
            return np.array([[int(p==row["label"]) for p,row in zip(r["arms"][name]["predictions"],rows)]
                            for r in records])
        indices=np.random.default_rng(137).integers(0,60,(10000,60))
        for k in ["base","starter20","direct30"]:
            delta=(correct("studio70")-correct(k)).mean(0)*100
            output["paired"][k]=dict(pp=round(float(delta.mean()),2),
                interval=np.quantile(delta[indices].mean(1),[.025,.975]).round(2).tolist())
    return output

if __name__=="__main__":
    res=summary(returns())
    print(json.dumps(res,indent=2))
    if len(res["runs"])!=3: raise SystemExit("Waiting for complete GPU results")
