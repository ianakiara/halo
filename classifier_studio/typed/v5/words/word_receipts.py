"""Verify the separately declared label-word SFT runs before enabling either scores or adapters."""
import hashlib,json,re,sys,tarfile
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from predict import BASE,REV,PIN,LABELS,require,digest
from words_model import verify_words
JOB="bdffb5d71204fa62f4d8"
TAR="40d6edfa1621922cb6707bee6a41c351774f4e18255b99916da65ae53bec5de8"
FOLDER=D/"returned"/JOB
SIZES=dict(public20=20,reviewed22=22,import44=44,import46=46)
NAMES=dict(public20="20 public labels",reviewed22="20 labels + 2 reviewed",import44="44 imported tasks",import46="44 imported + 2 reviewed")

def fingerprint(rows):
    return hashlib.sha256(json.dumps([[r["text"],r["label"]] for r in rows],ensure_ascii=False,
                          separators=(",",":")).encode()).hexdigest()

def attached():
    archive=D/"jobs"/JOB/"studio.tar"
    require(digest(archive)==TAR,"Changed training job")
    with tarfile.open(archive) as bundle:
        manifest=json.load(bundle.extractfile("manifest.json"))
        for name,sha in manifest["files"].items():
            require(sha==digest(D/name)==hashlib.sha256(bundle.extractfile(name).read()).hexdigest(),"Changed training input")
        return json.load(bundle.extractfile("inputs.json"))

def check():
    tests=attached()
    hashes={}
    for line in (FOLDER/"SHA256SUMS").read_text().splitlines():
        m=re.fullmatch(r"([0-9a-f]{64})  \./([a-zA-Z0-9./_-]+)",line)
        require(m,"Invalid receipt line")
        f=FOLDER/m[2]
        require(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(FOLDER.resolve())
                and m[2] not in hashes and digest(f)==m[1],"Incomplete or damaged SFT return")
        hashes[m[2]]=m[1]
    needed={"result.json","jobid.txt","progress.tsv","wall_seconds.txt","preflight.json"}
    needed.update(f"{arm}/{name}" for arm in SIZES for name in ["adapter_model.safetensors","adapter_config.json","training.log"])
    require(needed<=set(hashes) and (FOLDER/"jobid.txt").read_text().strip()==JOB and
            (FOLDER/"progress.tsv").read_text().strip().endswith("\tfinished"),"Unfinished SFT job")
    result=json.loads((FOLDER/"result.json").read_text())
    expect=dict(model=BASE,revision=REV,halo=PIN,seed=17,steps=40,batch=4,developmentOnly=True,mode="stock-sft",
        inputSHA256=digest(D/"inputs.json"),sizes=SIZES,labelTokens=[4608,38637,32390,68483,72137])
    require(json.loads((FOLDER/"preflight.json").read_text())==expect and
        all(result[k]==v for k,v in expect.items()) and result["status"]=="finished" and
        set(result["arms"])==set(SIZES)|{"base"},"Wrong SFT protocol")
    models={}
    stats=dict(receipt=digest(FOLDER/"SHA256SUMS"),seconds=int((FOLDER/"wall_seconds.txt").read_text()),
               device=result["device"],dev={},checks={},weights={})
    for name,targets in [("dev",["base","public20","reviewed22"]),("checks",["base","import44","import46"])]:
        gold=[row["label"] for row in tests[name]]
        require(len(gold)==(60 if name=="dev" else 15),"Wrong development set")
        for key in targets:
            arm=result["arms"][key]
            runs=arm[name]
            require([r["seed"] for r in runs]==[17,29,43],"Expected three evaluation orders")
            scores=[]
            for run in runs:
                preds=run["predictions"]
                require(len(preds)==len(gold) and set(preds)<=set(LABELS),"Wrong prediction set")
                n=sum(a==b for a,b in zip(preds,gold))
                require(n==run["correct"],"Wrong headline")
                scores.append(n)
            stats[name][key]=scores
            if key=="base":continue
            require(hashes[key+"/adapter_model.safetensors"]==arm["adapterSHA256"] and
                    hashes[key+"/adapter_config.json"]==arm["configSHA256"],"Adapter hash mismatch")
            verify_words(FOLDER/key)
            model_id="sft-"+key
            stats["weights"][key]=arm["adapterSHA256"]
            models[model_id]=dict(id=model_id,title=NAMES[key]+" · tag words",n=len(gold),correct=scores[0],
                fingerprint=fingerprint(tests[key]),sha=arm["adapterSHA256"],config=arm["configSHA256"],
                labels=LABELS,development=True)
    return models,stats
if __name__=="__main__":print(json.dumps(check()[1],indent=2))
