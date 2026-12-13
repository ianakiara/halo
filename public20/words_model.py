"""Unchanged Halo runs SFT. The only legal next tokens come from the project's tag list."""
from pathlib import Path
import json
from common import BASE, REV, LABELS, require, offline
from prompt import prefix, targets

def verify_words(adapter):
    import safetensors
    path=Path(adapter)
    cfg=json.loads((path/"adapter_config.json").read_text())
    require(cfg["task_type"]=="CAUSAL_LM" and cfg["peft_type"]=="LORA" and
            cfg["base_model_name_or_path"]==BASE and cfg.get("revision") in (None,REV) and
            cfg["r"]==16 and cfg["lora_alpha"]==32 and
            set(cfg["target_modules"])=={"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"},"Unexpected word adapter")
    with safetensors.safe_open(str(path/"adapter_model.safetensors"),framework="pt",device="cpu") as f:
        names=f.keys()
        require(any("lora_A" in k for k in names) and any("lora_B" in k for k in names),"Missing word weights")

class WordModel:
    def __init__(self,adapter=None,*,device="cuda",source=BASE,labels=LABELS):
        offline()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        opt=dict(local_files_only=True,trust_remote_code=False)
        if source==BASE:opt["revision"]=REV
        self.device=device
        self.labels=labels
        self.tok=AutoTokenizer.from_pretrained(source,**opt)
        self.tok.padding_side="left"
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.ids=targets(self.tok,labels)
        require(len(set(self.ids))==len(labels),"Indistinguishable first tokens")
        model=AutoModelForCausalLM.from_pretrained(source,**opt,dtype=torch.float32,
              attn_implementation="sdpa",pad_token_id=self.tok.pad_token_id)
        if adapter is not None:
            import peft
            verify_words(adapter)
            model=peft.PeftModel.from_pretrained(model,adapter,local_files_only=True,is_trainable=False)
        self.model=model.to(device).eval()

    def classify(self,texts):
        import torch
        require(1<=len(texts)<=8 and all(isinstance(t,str) and t.strip() for t in texts),"Use 1 to 8 messages")
        rows=[{"input_ids":prefix(self.tok,text,self.labels)} for text in texts]
        require(max(len(r["input_ids"]) for r in rows)<=1024,"Conversation exceeds context length")
        batch=self.tok.pad(rows,return_tensors="pt").to(self.device)
        with torch.inference_mode():
            raw=self.model(**batch,logits_to_keep=1,use_cache=False)
            logits=raw.logits[:,-1,self.ids].float()
            require(tuple(logits.shape)==(len(rows),len(self.labels)) and torch.isfinite(logits).all().item(),"Invalid score")
            return [[self.labels[i] for i in row] for row in logits.argsort(dim=-1,descending=True).tolist()]
