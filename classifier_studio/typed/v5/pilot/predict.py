"""Inference shared by Studio and the three-seed Halo comparison. Never generates text."""
from __future__ import annotations
import hashlib, importlib.util, json, os, sys
from pathlib import Path

PIN = 'db5cca3f2f529557a50dc9c76d116469dfbbdb32'
TREE = "39ea7f105b533f25337fa1b7974cbab54e198577"
BASE = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
LABELS = ["account","billing","delivery","refund","technical"]
STOCK = "2fcd34813e335654ec1c1485018e4c705ef841f7ebbcbb49c56905622544e461"
WEIGHTS = {
    "model.safetensors":"f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "config.json":"660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json":"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json":"d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}

def require(ok, reason):
    if not ok: raise ValueError(reason)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(2**22),b''): h.update(part)
    return h.hexdigest()

def verified_model(folder):
    base=Path(folder).resolve()
    require(all(digest(base/k)==v for k,v in WEIGHTS.items()),"Unexpected Qwen snapshot")
    return str(base)

def stock(path,portable=False):
    root=Path(path).resolve()
    src=root/"scripts/training/classification.py"
    require(digest(src)==STOCK, "Use the same Halo classification code as training")
    sys.path.insert(0,str(root))
    if portable:
        # The CLI imports GPU kernels. Inference only needs the exact text preprocessing.
        from halo.data.chat_render import render_chat_template,tokenize_rendered
        from halo.data.conversation import chat_template_kwargs
        class TextOnly:
            @staticmethod
            def build_label_list(splits):
                return sorted(splits["train"])
            @staticmethod
            def tokenize_classification_row(row,*,tokenizer,max_length,**kwargs):
                text=render_chat_template(tokenizer,[{"role":"user","content":row["text"]}],
                       **chat_template_kwargs(row,False,None,None))
                return tokenize_rendered(tokenizer,text,truncation=True,max_length=max_length)
        return TextOnly
    spec=importlib.util.spec_from_file_location("studio_halo_classification",src)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def verify_adapter(path, labels):
    from safetensors import safe_open
    path=Path(path)
    cfg=json.loads((path/"adapter_config.json").read_text())
    require(cfg["task_type"]=="SEQ_CLS" and cfg["peft_type"]=="LORA" and
            cfg["base_model_name_or_path"]==BASE and "score" in cfg["modules_to_save"]
            and cfg.get("revision") in (None,REV),"Unexpected adapter configuration")
    with safe_open(str(path/"adapter_model.safetensors"),framework="pt",device="cpu") as f:
        names=[k for k in f.keys() if k.endswith("score.weight")]
        require(len(names)==1 and f.get_slice(names[0]).get_shape()[0]==len(labels),"Missing topic head")

def offline():
    os.environ.update(HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",TOKENIZERS_PARALLELISM="false",
        HF_DATASETS_DISABLE_PROGRESS_BARS="1",PYTHONDONTWRITEBYTECODE="1")

class Classifier:
    def __init__(self,root,adapter=None,*,device="cuda",source=BASE,labels=LABELS):
        offline()
        import torch
        from transformers import AutoModelForCausalLM,AutoModelForSequenceClassification,AutoTokenizer
        self.device=device
        self.labels=labels
        self.lib=stock(root,portable=device=='cpu')
        require(self.lib.build_label_list({"train":set(labels)})==labels,"Label order differs from training")
        opts=dict(local_files_only=True,trust_remote_code=False)
        if source==BASE: opts["revision"]=REV
        self.tok=AutoTokenizer.from_pretrained(source,**opts)
        if self.tok.pad_token_id is None: self.tok.pad_token=self.tok.eos_token
        self.ids={k:i for i,k in enumerate(labels)}
        self.adapter=adapter
        opts.update(dtype=torch.float32,attn_implementation="sdpa",pad_token_id=self.tok.pad_token_id)
        if adapter is None:
            require(labels==LABELS,"The base prompt is for the five support topics")
            self.tok.padding_side="left"
            self.letters=[self.tok.encode(x,add_special_tokens=False) for x in "ABCDE"]
            require(all(len(x)==1 for x in self.letters),"Multi-token choice")
            model=AutoModelForCausalLM.from_pretrained(source,**opts)
        else:
            import peft
            self.tok.padding_side="right"
            verify_adapter(adapter,labels)
            base=AutoModelForSequenceClassification.from_pretrained(source,**opts,num_labels=len(labels),
                label2id=self.ids,id2label=dict(enumerate(labels)),problem_type="single_label_classification")
            model=peft.PeftModel.from_pretrained(base,adapter,local_files_only=True,is_trainable=False)
        self.model=model.to(device).eval()

    def prompt(self,text):
        instructions=("Choose the primary topic of the support conversation. "
                      "A account access or settings, B billing and charges, C delivery and shipments, "
                      "D returns and refunds, E technical problems. Answer with one letter only.")
        return self.tok.apply_chat_template([dict(role="system",content=instructions),dict(role="user",content=text)],
                            add_generation_prompt=True,enable_thinking=False,tokenize=False)

    def classify(self,texts):
        import torch
        require(0<len(texts)<=4 and all(isinstance(t,str) and t.strip() for t in texts),"Use 1–4 conversations")
        with torch.inference_mode():
            if self.adapter is None:
                batch=self.tok([self.prompt(t) for t in texts],padding=True,return_tensors="pt",add_special_tokens=False)
                require(batch.input_ids.size(1)<=1024,"Conversation too long")
                out=self.model(**batch.to(self.device),logits_to_keep=1,use_cache=False)
                logits=out.logits[:,-1,[x[0] for x in self.letters]].float()
            else:
                rows=[self.lib.tokenize_classification_row({"text":t},tokenizer=self.tok,max_length=1025,
                       label_to_id=self.ids,is_multi_label=False,text_field="text") for t in texts]
                require(max(len(r["input_ids"]) for r in rows)<=1024,"Conversation too long")
                batch=self.tok.pad(rows,return_tensors="pt").to(self.device)
                logits=self.model(**batch).logits.float()
            require(tuple(logits.shape)==(len(texts),len(self.labels)) and torch.isfinite(logits).all().item(),
                    "Unexpected scores")
            return [[self.labels[i] for i in row] for row in logits.argsort(dim=-1,descending=True).tolist()]
