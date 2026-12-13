"""Reproduce the support experiment. The default is a full one-GPU job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MODELS = ("base", "public20")


def run(args):
    started = time.monotonic()
    if args.out is None:
        target = Path(tempfile.mkdtemp(prefix="studio-"))
    else:
        target = args.out.resolve()
        target.mkdir(exist_ok=False, parents=True)
    print("Output", target, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    access = "--cached" if args.cached else "--online"
    if not args.cached:
        env.update(HF_HOME=str(target / "cache"), HF_HUB_CACHE=str(target / "cache/hub"),
                   HUGGINGFACE_HUB_CACHE=str(target / "cache/hub"))

    def invoke(script, *flags):
        subprocess.run([sys.executable, "-B", "public20/"+script, access, *flags], cwd=ROOT,
                       env=env, check=True)

    if args.adapter is None:
        invoke("train.py", "--out", str(target / "public20"))
        fit = json.loads((target/"public20/result.json").read_text())
        if fit["training"] != "finished":
            raise ValueError("No completed training record")
        adapter = target / "public20/model/checkpoint-40"
        digest = fit["adapterSHA256"]
    else:
        fit = None
        adapter = args.adapter.resolve(strict=True)
        digest = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    records = []
    for seed in [17,29,43]:
        pair = {}
        for name in MODELS:
            output = target / f"{name}-{seed}.json"
            flags = ["--model","base"] if name=="base" else ["--model",str(adapter),"--adapter-sha256",digest]
            invoke("evaluate.py", "--seed", str(seed), "--device", args.device, "--output", str(output), *flags)
            row = json.loads(output.read_text())
            pair[name] = row
        if pair["base"]["dataSHA256"] != pair["public20"]["dataSHA256"] or any(
            r["n"] != 60 or r["seed"] != seed or len(r["predictions"]) != r["n"] for r in pair.values()
        ):
            raise ValueError("Evaluation inputs do not match")
        records.append({"seed":seed, "baseline":pair["base"]["correct"], "adapter":pair["public20"]["correct"],
                        "dataSHA256":pair["base"]["dataSHA256"]})
    report = {"training":fit,"device":args.device, "adapterSHA256":digest,
              "bootstrap":access,"orders":records,"totalSeconds":round(time.monotonic()-started,3)}
    (target/"run.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="New scratch directory. Defaults to a fresh temporary directory")
    parser.add_argument("--adapter",type=Path,help="Score a local adapter without running a new fit")
    parser.add_argument("--cached",action="store_true",help="Use pinned cached inputs only")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    options=parser.parse_args()
    if options.device=="cpu" and options.adapter is None:
        parser.error("CPU scoring needs an existing --adapter. Halo training requires CUDA.")
    run(options)
