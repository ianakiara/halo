import { useId } from "react";
import { FileText } from "lucide-react";

// Small paper cutouts. The same ink, edge highlights and cast light carry into the file drop.
export function TaskArt({ id }: { id?: string }) {
  const tint = useId();
  const shield = id === "aegis-2.0-prompt-safety";
  const bubble = id === "wiki-toxic-fallback";
  const colors = shield ? ["#89bbff", "#3776df", "#1950b6"]
    : bubble ? ["#7ed9b7", "#21a185", "#08705e"] : ["#ffcf75", "#f39c26", "#c36b0a"];
  const [light, mid, edge] = colors;
  if (!shield && !bubble && id !== "support-triage-3way") {
    return <span aria-hidden="true" className="task-art plain-art"><FileText /></span>;
  }
  return (
    <svg aria-hidden="true" className="task-art" viewBox="0 0 56 56" fill="none" strokeLinejoin="round" strokeLinecap="round">
      <defs>
        <linearGradient id={tint} x1="0" y1="0" x2=".61" y2="1">
          <stop stopColor={light}/><stop offset=".82" stopColor={mid}/><stop offset="1" stopColor={edge}/>
        </linearGradient>
      </defs>
      {shield ? <g transform="rotate(-7 28 28)">
        <path d="M29 7 47 14v12q0 16-18 24Q11 42 11 26V14Z" fill={edge} stroke={edge} strokeWidth="2"/>
        <path d="M28 5 46 12v12q0 16-18 24Q10 40 10 24V12Z" fill={"url(#"+tint+")"} stroke={edge}/>
        <path d="M28 8 43 14V24q0 14-15 21-15-7-15-21V14Z" stroke="white" opacity=".55"/>
        <path d="M28 9v35q-14-7-14-20v-9Z" fill="white" opacity=".09"/>
        <path d="m20 26 5 5 11-12" stroke={edge} strokeWidth="5"/>
        <path d="m20 25 5 5 11-12" stroke="white" strokeWidth="4"/>
      </g> : bubble ? <>
        <g transform="rotate(10 32 21)">
          <path d="M19 8h25q6 0 6 6v14q0 6-6 6h-1l.5 7-10-7H19q-6 0-6-6V14q0-6 6-6Z" fill="#c8f1de" stroke={edge}/>
          <path d="M24 15h17m-17 5h14" stroke="#3b9679" strokeWidth="2"/>
        </g>
        <g transform="rotate(-7 24 33)">
          <path d="M13 19h23q6 0 6 6v12q0 6-6 6H22l-10 6v-6q-6 0-6-6V25q0-6 7-6Z" fill={edge} stroke={edge} strokeWidth="1.7"/>
          <path d="M13 17h23q6 0 6 6v12q0 6-6 6H22l-10 6v-6q-6 0-6-6V23q0-6 7-6Z" fill={"url(#"+tint+")"} stroke={edge}/>
          <path d="M8 25q0-6 6-6h22" stroke="white" opacity=".65"/>
          {[16,24,32].map(x=><circle key={x} cx={x} cy="29" r="2.3" fill="#fff"/>)}
        </g>
      </> : <g transform="rotate(-13 28 28)">
        <rect x="9" y="11" width="40" height="28" rx="4" fill="#fff4d9" stroke="#c77e26" transform="rotate(25 28 28)"/>
        <path d="M8 15h40q2 0 2 3v6a5 5 0 0 0 0 10v6q0 3-3 3H9q-3 0-3-3v-6a5 5 0 0 0 0-10v-6q0-3 2-3Z" fill={edge} stroke={edge}/>
        <path d="M8 13h40q2 0 2 3v6a5 5 0 0 0 0 10v6q0 3-3 3H9q-3 0-3-3v-6a5 5 0 0 0 0-10v-6q0-3 2-3Z" fill={"url(#"+tint+")"} stroke={edge}/>
        <path d="M9 15h39" stroke="#fff6cd"/>
        <path d="M35 14v27" stroke="#97520e" strokeDasharray="2 3"/>
        <path d="M16 24h13m-13 6h9" stroke="#82450c" strokeWidth="2.3"/>
      </g>}
    </svg>
  );
}

export function FileArt() {
  const id = useId();
  return <svg className="file-art" aria-hidden="true" viewBox="0 0 226 150" fill="none">
    <defs>
      <linearGradient id={id+'face'} x2=".2" y2="1">
        <stop stopColor="#ffd49a"/><stop offset=".26" stopColor="#ffb354"/><stop offset="1" stopColor="#ff7928"/>
      </linearGradient>
      <linearGradient id={id+'paper'} x1=".2" x2=".72" y2="1">
        <stop stopColor="#fffffe"/><stop offset=".6" stopColor="#fffdfa"/><stop offset="1" stopColor="#decfb7"/>
      </linearGradient>
      <radialGradient id={id+'shade'}>
        <stop stopColor="#86481b" stopOpacity=".27"/><stop offset="1" stopColor="#86481b" stopOpacity="0"/>
      </radialGradient>
      <pattern id={id+'mesh'} width="3" height="3" patternUnits="userSpaceOnUse">
        <circle cx="1" cy="1" r=".65" fill="#9b3b06" opacity=".17"/>
      </pattern>
    </defs>
    <ellipse cx="116" cy="131" rx="94" ry="12" fill={"url(#"+id+"shade)"}/>
    <g transform="rotate(-5 115 82)" strokeLinejoin="round" strokeLinecap="round">
      <path d="M39 45q0-6 6-6h42q4 0 6 3l7 8h77q6 0 6 7v67q0 6-6 6H48q-7 0-7-6Z" fill="#f48728" stroke="#c9630d" strokeWidth="1.4"/>
      <path d="M41 48q0-7 5-7h40q4 0 6 3l7 8h78" stroke="#ffcc77" strokeWidth="2"/>
      <g className="file-pages">
        <g transform="rotate(-10 113 78)">
          <rect x="59" y="19" width="95" height="95" rx="6" fill="#b5d7ff" stroke="#467cc0"/>
          <path d="M68 29h45m-45 6h31m-31 6h47" stroke="#6c9fe1" strokeWidth="2.6"/>
        </g>
        <g transform="rotate(12 121 79)">
          <rect x="78" y="20" width="92" height="94" rx="6" fill="white" stroke="#aba699"/>
          <rect x="70" y="15" width="93" height="92" rx="6" fill={"url(#"+id+"paper)"} stroke="#bfb5a4"/>
          {[0,1,2,3].map((n)=><g key={n} transform={'translate(82 '+(28+n*12)+')'}>
            <rect width="7" height="7" rx="1.75" fill={['#ec7740','#419c84','#588fc9','#419c84'][n]}/>
            <path d={'M13 3.5h'+[45,53,34,46][n]} stroke="#b3b2aa" strokeWidth="3"/>
          </g>)}
        </g>
      </g>
      <g className="file-flap">
        <path d="M43 66h63q4 0 9-5l5-5q3-3 9-3h57q6 0 5 7l-9 64q-1 7-8 7H48q-7 0-8-6l-4-52q-1-7 7-7Z" fill="#db5f14" stroke="#be5315" strokeWidth="1.4"/>
        <path d="M43 65h63q4 0 9-5l5-5q3-3 9-3h57q6 0 5 7l-9 62q-1 7-8 7H48q-7 0-8-6l-4-50q-1-7 7-7Z" fill={"url(#"+id+"face)"} stroke="#da6919"/>
        <path d="M38 73q0-6 6-6h62q5 0 10-5l6-6q2-2 8-2h55q5 0 4 5" stroke="#ffefc5" strokeWidth="1.8"/>
        <path d="m42 91 139-14-4 46H46Z" fill={"url(#"+id+"mesh)"}/>
        <g transform="translate(55 94)">
          <rect width="45" height="19" rx="3" fill="#fff5dc" stroke="#ce6924"/>
          <path d="M7 5v9m3-9v9m3-9v9m5-9v9m2-9v9m5-9v9m4-9v9m2-9v9m5-9v9" stroke="#98581e" strokeWidth="1.4"/>
        </g>
      </g>
    </g>
  </svg>;
}

