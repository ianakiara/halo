type Budget={chat:number;usd:number}
type Availability={
  profile:{models:{family:string;cents:number}[]}
  remaining:Budget
  ready:boolean;connected?:boolean;blocked?:boolean;busy?:boolean
}

export function fits(cost:Budget,remaining:Budget){
  return cost.chat<=remaining.chat&&cost.usd<=remaining.usd+1e-9
}

export function writerStatus(s:Availability){
  // Also handle older local services that report connectivity as readiness.
  const routes=s.profile.models
  const minCents=Math.min(...routes.flatMap(a=>routes.filter(b=>a.family!==b.family).map(b=>a.cents+b.cents)))
  const minimum={chat:2,usd:minCents/100}
  const short=!fits(minimum,s.remaining)
  const reason=short?"allowance":s.blocked?"paused":s.busy?"busy":s.connected===false?"offline":s.ready!==true?"unavailable":null
  return {minimum,short,reason,ready:reason===null}
}
