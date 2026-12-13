"""Score the unmodified Qwen model or a saved LoRA using the same held-aside conversations."""
import argparse, gc, json, random, time
from pathlib import Path
from predict import BASE, REV, LABELS, Classifier, digest, offline, require

HERE=Path(__file__).resolve().parent
DATA="d03800690728338007fac2c2319b60cef657c4fdc68a24c8d19dc06b6a9116c3"
SEEDS=[17,29,43]

def data():
    require(digest(HERE/"case.json")==DATA,"Conversation set differs")
    return json.loads((HERE/'case.json').read_text())

def metrics(rows,preds):
    gold=[r['label'] for r in rows]
    require(len(gold)==len(preds)==60 and set(preds)<=set(LABELS),"Incomplete predictions")
    return dict(correct=sum(a==b for a,b in zip(preds,gold)),n=len(gold),predictions=preds,
           byTopic={t:[sum(a==b==t for a,b in zip(preds,gold)),gold.count(t)] for t in LABELS})

def evaluate(root,model,seed):
    offline()
    import torch
    require(torch.cuda.device_count()==1,"Use one visible GPU")
    torch.manual_seed(seed)
    rows=data()["check"]
    # Repeats of one checkpoint measure repeatability. Never count these as additional cases.
    order=list(range(len(rows)))
    random.Random(seed).shuffle(order)
    clf=Classifier(root,model)
    preds=[None]*len(rows)
    for j in range(0,len(rows),4):
        idx=order[j:j+4]
        ranked=clf.classify([rows[k]['text'] for k in idx])
        for k,rank in zip(idx,ranked): preds[k]=rank[0]
    del clf
    gc.collect()
    torch.cuda.empty_cache()
    out=metrics(rows,preds)
    if model is not None:
        out.update(adapterSHA256=digest(model/"adapter_model.safetensors"),
                   configSHA256=digest(model/"adapter_config.json"))
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock",type=Path,default=Path.cwd())
    ap.add_argument("--model",required=True,help="base or an on-disk adapter directory")
    ap.add_argument("--seed",choices=SEEDS,type=int,default=17)
    args=ap.parse_args()
    score=evaluate(args.stock,None if args.model=="base" else Path(args.model).resolve(),args.seed)
    print(json.dumps(dict(model=BASE,revision=REV,data=DATA,seed=args.seed,developmentOnly=True,**score)))
