"""One local, restart-safe spend ledger shared by CLI and UI. No implicit retries."""
from pathlib import Path
import datetime,json,sys,os,fcntl,urllib.request,urllib.error,math,uuid,contextlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'v2')]
from shape import encode,digest,read,write
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

DEEP='deepseek/deepseek-v4.1-flash-1017'
HY='tencent/hy4-flash'
NVIDIA='nvidia/nemotron-3.5-super-vl:free'
MODELS=(DEEP,HY,NVIDIA)
CAPS={'chat':48}
ARCHIVE=ROOT/'v3/live'
RESERVE={'chat':.02,'jev':.01}
LIMIT=1.
BASE=HERE/'live'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,obj):write(p,encode(obj)+'\n')
class Stop(RuntimeError):pass
class Invalid(ValueError):pass
def expect(cond,msg):
    if not cond:raise Invalid(msg)
def checked(value):
    if isinstance(value,float) and not math.isfinite(value):raise Invalid('Non-finite number')
    return value
def strict_json(s):
    def unique(pairs):
        d=dict(pairs)
        expect(len(d)==len(pairs),'Repeated field')
        return d
    return json.loads(s,object_pairs_hook=unique,parse_constant=lambda c:checked(float(c)))
def schema(props):
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)
def one_of(values):return dict(type='string',enum=list(values))
def body(model,name,text,props,writer=False):
    expect(model in MODELS and len(text.encode())<28000,'Request outside limits')
    request=dict(model=model,messages=[dict(role='user',content=text)],reasoning={'enabled':False},
        temperature=.85 if writer else .05,max_tokens=4100 if writer else 2600,stream=False,
        response_format={'type':'json_schema','json_schema':dict(name=name,strict=True,schema=schema(props))},
        provider={'allow_fallbacks':False,'require_parameters':True,
                  'max_price':{'prompt':.20,'completion':.65}})
    return request
def chat(request, key=os.environ.pop('OPENROUTER_API_KEY',None)):
    if not key:raise Stop('OpenRouter unavailable in the local service.')
    req=urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',encode(request).encode(),
        {'Content-Type':'application/json','Authorization':'Bearer '+key})
    with urllib.request.build_opener(NoRedirect).open(req,timeout=95) as resp:
        return strict_json(resp.read(1800000))
def decode_chat(response,requested):
    model=response.get('model','')
    # A free route can return the same model name without its route suffix.
    name=requested.removesuffix(':free')
    if not isinstance(model,str) or not (model in (requested,name) or (model.startswith(name+'-20') and model[len(name)+1:].replace('-','').isdigit())):
        raise Stop('Provider returned a different model.')
    item=response['choices'][0]
    msg=item['message']
    reasoning=(response['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens')
    if msg.get('reasoning') or msg.get('reasoning_details') or msg.get('reasoning_content') or reasoning not in (0,None):
        raise Stop('Provider returned reasoning. Thinking must stay off.')
    if item.get('finish_reason')!='stop' or not msg.get('content'):raise Invalid('Incomplete output')
    return strict_json(msg['content'])
@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise Stop('A review cycle is already running.') from None
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)
class Ledger:
    # Optional per-service model profile. The legacy CLI keeps its original settings.
    policy=None
    def compose(self,builder,*args):
        return self.policy.compose(builder,*args) if self.policy else builder(*args)
    def __init__(self,folder=BASE,chat_fn=chat,archive=None):
        self.home=Path(folder)
        self.send=chat_fn
        self.archive=Path(archive) if archive else ARCHIVE if self.home==BASE else None
    def records(self):
        return [read(p) for p in sorted((self.home/'calls').glob('*.json'))]
    def balance(self):
        rows=self.records()
        if self.archive:rows.extend(read(p) for p in (self.archive/'calls').glob('*.json'))
        counts={k:sum(r['kind']==k for r in rows) for k in CAPS}
        spent=sum(r.get('cost',r.get('reserved',RESERVE[r['kind']])) for r in rows)
        return dict(used=counts,remaining={k:CAPS[k]-v for k,v in counts.items()},usd=round(spent,9),
              limit=LIMIT,blocked=any(r.get('halt') or r['state']=='failed' and r.get('status')==429 for r in rows))
    def call(self,job,batch,kind,role,request,group,action):
        model=request['model']
        expect(kind=='chat' and role=='calibration' and model in (self.policy.models if self.policy else MODELS),'Unknown operation')
        with exclusive((self.archive if self.home==BASE else self.home)/'ledger.lock'):
            summary=self.balance()
            if summary['blocked']:raise Stop('Provider limit reached. No new calls will be sent.')
            current=read(self.home/'jobs'/job/'status.json')
            if current['mode']!='interactive' or not current.get('userRequested'):
                raise Stop('An explicit Studio request is required.')
            reserved=self.policy.reservation(current,request,action,group) if self.policy else RESERVE[kind]
            if summary['remaining'][kind]<=0 or summary['usd']+reserved>LIMIT+1e-9:
                raise Stop('Shared pilot allowance reached.')
            path=self.home/'calls'/(uuid.uuid4().hex+'.json')
            info=dict(prompts=current["prompts"],job=job,batch=batch,kind=kind,role=role,model=model,purpose=action,started=now(),
                      request_sha=digest(encode(request)),group=group,state='reserved')
            if self.policy:info.update(reserved=reserved,profile=self.policy.key,policy=self.policy.policy)
            dump(path,info)
        try:
            resp=self.send(request)
            info.update(returned=resp.get('model'),provider_id=resp.get('id'))
            cost=resp.get('usage',{}).get('cost')
            if not isinstance(cost,(float,int)) or isinstance(cost,bool) or not math.isfinite(cost) or cost<0:
                info['halt']=True
                raise Stop('Provider omitted billing data.')
            info.update(cost=cost,usage=resp['usage'],response_sha=digest(encode(resp)),provider=resp.get('provider'),
                        returned=resp.get('model'),provider_id=resp.get('id'),capture_id=resp.get('capture_id'))
            if cost>reserved:
                info['halt']=True
                raise Stop('Call exceeded its cost reservation.')
            if not info['provider_id']:raise Stop('No provider receipt.')
            info.update(thinking=False,reasoning_tokens=(resp['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens'))
            result=decode_chat(resp,model)
            if self.policy:self.policy.validate_reply(request,result)
            info.update(state='done',ended=now())
            dump(path,info)
            return result,info
        except Exception as exc:
            status=getattr(exc,'status',None) or getattr(exc,'code',None)
            info.update(state='failed',ended=now(),error=type(exc).__name__,status=status)
            if getattr(exc,'capture_id',None):info['capture_id']=exc.capture_id
            if isinstance(exc,urllib.error.HTTPError):
                try:
                    err=json.loads(exc.read(8192)).get('error',{})
                    msg=err.get('message','')
                    info['provider_error']=msg[:180] if isinstance(msg,str) and not any(x in msg.lower() for x in ['http','key','bearer','token','sk-','@']) else 'request rejected'
                    info['provider']=(err.get('metadata') or {}).get('provider_name')
                except Exception:pass
            dump(path,info)
            if isinstance(exc,Stop):raise
            if isinstance(exc,(ValueError,KeyError,TypeError,IndexError)):
                raise Stop('Unusable '+action+' response. No automatic retry.') from None
            raise Stop(action.capitalize()+' stopped'+(' (HTTP '+str(status)+')' if status else '')+'. No automatic retry.') from None
