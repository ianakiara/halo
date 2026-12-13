"""Local JSON helpers shared by the Studio services."""
import json, hashlib
def read(path): return json.loads(path.read_bytes())
def encode(obj): return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',',':'))
def digest(x): return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def lines(rows): return ''.join(encode(r)+'\n' for r in rows)
def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(data)
    tmp.replace(path)
