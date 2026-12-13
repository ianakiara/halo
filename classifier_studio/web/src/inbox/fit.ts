// Same objective as the offline control: balanced multinomial logistic regression,
// C=1, on L2-normalized, sublinear word and bigram TF-IDF. No model service.
export type Row = {text: string; label: string; group?: string}
export const words = (s: string) => s.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];
export const features=(text:string)=>words(text).filter(w=>[...w].length>=2)
export const exactKey=(text:string)=>text.trim().toLowerCase().replace(/\s+/g," ")
export function labels(rows: Row[]) {return [...new Set(rows.map(r=>r.label))].sort()}
const dot=(a: Float64Array,b: Float64Array) => {
  let x=0; for(let j=0;j<a.length;j++) x+=a[j]*b[j]; return x
}
function add(a: Float64Array, b: Float64Array, by: number) {
  for(let j=0;j<a.length;j++) a[j]+=by*b[j]
  return a
}
type Estimate = {loss:number; gradient: Float64Array}
// Limited-memory BFGS. Use a conservative line search for small, correlated datasets.
function minimize(n:number, evaluate:(v:Float64Array)=>Estimate) {
  let v:Float64Array=new Float64Array(n), state=evaluate(v)
  const memory:{s:Float64Array;y:Float64Array;sy:number}[]=[]
  for(let i=0;i<140;i++){
    const q=state.gradient.slice()
    if(dot(q,q)<1e-12) break
    const weights:number[]=[]
    for(let j=memory.length-1;j>=0;j--){
      const {s,y,sy}=memory[j]
      weights[j]=dot(s,q)/sy
      add(q,y,-weights[j])
    }
    const last=memory.at(-1)
    if(last) {
      const scale=last.sy/dot(last.y,last.y)
      for(let k=0;k<n;k++) q[k]*=scale
    }
    for(const [j,{s,y,sy}] of memory.entries()) add(q,s,weights[j]-dot(y,q)/sy)
    let step=1
    const slope=dot(state.gradient,q)
    if(slope<=0)break
    let next=add(v.slice(),q,-step), result=evaluate(next)
    while(result.loss>state.loss-0.0001*step*slope && step>1e-10) {
      step/=2; next=add(v.slice(),q,-step); result=evaluate(next)
    }
    if(result.loss>=state.loss) break
    const s=add(next.slice(),v,-1), y=add(result.gradient.slice(),state.gradient,-1), sy=dot(s,y)
    if(sy>1e-14) memory.push({s,y,sy})
    if(memory.length>7) memory.shift()
    v=next;state=result
  }
  return v
}
function counts(text:string) {
  const terms=features(text)
  const out=new Map<string,number>()
  function inc(word:string){out.set(word,(out.get(word)??0)+1)}
  for(const [i,w] of terms.entries()){inc(w); if(i) inc(terms[i-1]+' '+w)}
  return out
}
type Features=[number,number][]
export function fit(rows:Row[]) {
  const tags=labels(rows), K=tags.length
  if(K<2||K>12)throw Error("Use 2 to 12 different tags in your starting examples.")
  const docs=rows.map(r=>counts(r.text)), freq=new Map<string,number>()
  if(docs.some(d=>!d.size))throw Error("Use at least one word of two or more characters per example.")
  const knownTags=new Map(rows.map(r=>[exactKey(r.text),r.label]))
  if(knownTags.size!==rows.length)throw Error("A conversation repeats in training. Keep one copy.")
  for(const d of docs)for(const t of d.keys())freq.set(t,(freq.get(t)??0)+1)
  const vocab=[...freq.keys()], indexes=new Map(vocab.map((w,i)=>[w,i+1]))
  const stride=vocab.length+1
  if(stride*K>450000)throw Error("This vocabulary is large. Start with fewer or shorter examples.")
  const idf=vocab.map(w=>1+Math.log((rows.length+1)/(freq.get(w)!+1)))
  function project(doc:Map<string,number>) {
    const x:Features=[]
    let norm=0
    for(const [w,c] of doc) {
      const j=indexes.get(w)
      if(j){const a=(1+Math.log(c))*idf[j-1];norm+=a*a;x.push([j,a])}
    }
    norm=Math.sqrt(norm)
    for(const pair of x)pair[1]/=norm
    return x
  }
  const X=docs.map(project), Y=rows.map(r=>tags.indexOf(r.label))
  const balance=tags.map((_,k)=>rows.length/(K*Y.filter(y=>y===k).length))
  function logits(x:Features,v:Float64Array) {
    const z=new Float64Array(K)
    for(let k=0;k<K;k++){
      const a=k*stride
      z[k]=v[a]
      for(let j=0;j<x.length;j++)z[k]+=x[j][1]*v[a+x[j][0]]
    }
    return z
  }
  const model=minimize(K*stride,v=>{
    const g=v.slice()
    // Intercepts are free. All other parameters get a squared weight penalty.
    for(let k=0;k<K;k++) g[k*stride]=0
    let loss=.5*dot(g,g)
    for(let i=0;i<X.length;i++){
      const y=Y[i], b=balance[y], z=logits(X[i],v), top=Math.max(...z)
      let denominator=0
      for(let k=0;k<K;k++)denominator+=Math.exp(z[k]-top)
      loss+=b*(Math.log(denominator)+top-z[y])
      for(let k=0;k<K;k++){
        const a=k*stride, error=b*(Math.exp(z[k]-top)/denominator-Number(k===y))
        g[a]+=error
        for(const [idx,value] of X[i])g[a+idx]+=error*value
      }
    }
    return {loss,gradient:g}
  })
  return function predict(text:string) {
    const x=project(counts(text)), z=logits(x,model)
    const [a,b]=tags.map((_,i)=>i).sort((i,j)=>z[j]-z[i])
    // Keep training matches distinct from fresh model predictions.
    const known=knownTags.get(exactKey(text))
    const margin=x.length?z[a]-z[b]:-1
    const tied=margin>=0&&margin<1e-10
    const terms=x.map(([i,value])=>({w:vocab[i-1],effect:value*(model[a*stride+i]-model[b*stride+i])}))
      .filter(t=>t.effect>0&&!['customer','support'].includes(t.w))
      .sort((u,v)=>v.effect-u.effect).slice(0,3).map(t=>t.w)
    return {label:known??(x.length&&!tied?tags[a]:""),other:tags[b],terms,known:!!known,margin,tied}
  }
}
export type Predictor=ReturnType<typeof fit>
