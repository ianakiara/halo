import { useId } from "react";

const palettes = [
  ["#5195ee", "#2860c6"], ["#49b899", "#167a65"], ["#f6ad47", "#c5781b"],
  ["#aa8cdb", "#7758ad"], ["#ef8373", "#c45446"],
];

export function labelColor(index: number) {
  return palettes[index % palettes.length][0];
}

export function LabelArt({ index }: { index: number }) {
  const [ink, edge] = palettes[index % palettes.length];
  const id = useId();
  return (
    <svg className="label-art" viewBox="0 0 56 56" aria-hidden="true" fill="none" strokeLinejoin="round">
      <defs>
        <linearGradient id={id} x1=".2" x2=".6" y2="1">
          <stop stopColor={ink}/><stop offset=".95" stopColor={edge}/>
        </linearGradient>
      </defs>
      <g transform="rotate(-11 28 28)" stroke={edge}>
        <path d="M8 17Q8 14 12 14H35L51 29Q52 31 50 33L36 46H11Q8 46 8 43Z" fill={edge}/>
        <path d="M6 15Q6 12 10 12H34L49 26Q51 28 49 30L34 43H10Q6 43 6 39Z" fill={"url(#"+id+")"}/>
        <path d="M8 17Q8 14 11 14H33L47 27" stroke="#fff" strokeOpacity=".6"/>
        <circle cx="38" cy="28" r="3.9" fill="white" strokeWidth="1.4"/>
        <path d="M14 25H26M14 31H23" stroke="white" strokeOpacity=".9" strokeWidth="2.6" strokeLinecap="round"/>
      </g>
    </svg>
  );
}

// Shared paper, inks and light for the four steps after the folder in Task.
export function StepArt({ kind }: {kind: "shape" | "generate" | "review" | "export"}) {
  const id = useId();
  const orange = "url(#" + id + "-orange)";
  const gold = "url(#" + id + "-gold)";
  const page = "url(#" + id + "-page)";
  const glass = "url(#" + id + "-glass)";
  return (
    <svg viewBox="0 0 180 124" className={"step-art art-" + kind} fill="none" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <defs>
        <linearGradient id={id+"-orange"} x2=".2" y2="1">
          <stop stopColor="#ffbb68"/><stop offset=".75" stopColor="#fc792c"/><stop offset="1" stopColor="#e7621e"/>
        </linearGradient>
        <linearGradient id={id+"-gold"} x2=".3" y2="1">
          <stop stopColor="#ffe191"/><stop offset="1" stopColor="#ffa442"/>
        </linearGradient>
        <linearGradient id={id+"-page"} x2=".15" y2="1">
          <stop stopColor="#fff"/><stop offset="1" stopColor="#fff8e8"/>
        </linearGradient>
        <linearGradient id={id+"-glass"} x2=".5" y2="1">
          <stop stopColor="#f8ffff"/><stop offset="1" stopColor="#b8e0fa"/>
        </linearGradient>
      </defs>
      {kind === "shape" && <g stroke="#ad6026">
        <g transform="rotate(-12 82 63)">
          <rect x="35" y="25" width="97" height="81" rx="6" fill="#e68a38"/>
          <rect x="34" y="22" width="97" height="81" rx="6" fill={orange}/>
          <path d="M37 62V28Q37 25 40 25H125" stroke="#ffe1a5" strokeWidth="2"/>
        </g>
        <g transform="rotate(4 83 66)">
          <rect x="47" y="15" width="83" height="92" rx="5" fill="#f0dfbe" stroke="#a59783"/>
          <rect x="45" y="12" width="83" height="92" rx="5" fill={page} stroke="#aaa396"/>
          <rect x="65" y="8" width="42" height="13" rx="4" fill="#8babd4" stroke="#416184"/>
          <path d="M68 16V12Q68 11 70 11H103" stroke="#e8f5ff" strokeWidth="2"/>
          {["#4889de","#42a784","#f7a336"].map((color,i) =>
            <g key={color} transform={"translate(58 "+(31+i*23)+")"}>
              <rect width="13" height="13" rx="3" fill={color} stroke="#0002"/>
              <path d="M21 3H53M21 10H44" stroke="#acaaa1" strokeWidth="2.5"/>
            </g>)}
        </g>
        <g transform="rotate(34 128 66)">
          <path d="M120 33h15v59l-7.5 15-7.5-15Z" fill="#ffe3ae"/>
          <path d="M120 34h15v58l-5-2-5 2-5-2Z" fill={gold}/>
          <path d="M131 37h4v55l-4-2Z" stroke="none" fill="#df7323"/>
          <path d="M123 37V87" stroke="#fff1ab" strokeWidth="2"/>
          <path d="M124 101h7l-3.5 6Z" fill="#484440" stroke="#454441"/>
          <rect x="120" y="18" width="15" height="15" rx="4" fill="#ff876f"/>
          <rect x="119" y="28" width="17" height="8" rx="2" fill="#c8def3" stroke="#567694"/>
        </g>
      </g>}
      {kind === "generate" && <g stroke="#af612c" transform="rotate(-5 90 70)">
        <path d="M32 75 49 44H130L149 75v31H32Z" fill={gold}/>
        <path d="M37 80 54 50h73l18 30v16H37Z" fill="#b76122"/>
        <g className="loose-sheets">
          <rect transform="rotate(-13 78 65)" x="43" y="20" width="72" height="70" rx="5" fill="#96c4ff" stroke="#4374ae"/>
          <rect transform="rotate(12 109 72)" x="65" y="18" width="73" height="75" rx="5" fill="#9cdac7" stroke="#438577"/>
          <g transform="rotate(4 91 64)" stroke="#b3a690">
            <rect x="53" y="11" width="76" height="85" rx="5" fill={page}/>
            <path d="M64 24H83" stroke="#f2973e" strokeWidth="6"/>
            <path d="M63 36H112M63 45H102M63 54H116M63 63H91" stroke="#9eacba" strokeWidth="3"/>
          </g>
        </g>
        <path d="M33 73h31q4 0 6 6t6 6h29q4 0 6-6t6-6h30v33q0 5-6 5H39q-6 0-6-5Z" fill="#d86425"/>
        <path d="M32 70h33q4 0 6 6t6 6h27q4 0 6-6t6-6h33v33q0 5-6 5H38q-6 0-6-5Z" fill={orange}/>
        <path d="M35 96V73H62M117 73H146" stroke="#ffde9b" strokeWidth="2"/>
        <path d="M76 95h29" stroke="#aa521c" strokeWidth="6"/>
        <path d="M76 94h29" stroke="#fdf5d6" strokeWidth="4"/>
        <path d="M147 10Q148 22 159 23Q148 24 147 36Q146 24 135 23Q146 22 147 10Z" fill={gold} stroke="#d67c17"/>
        <path d="M28 25V38M22 31H34" strokeWidth="3" stroke="#ffab40"/>
      </g>}
      {kind === "review" && <g>
        <g transform="rotate(-9 77 57)" stroke="#a78d68">
          <rect x="33" y="21" width="86" height="85" rx="7" fill={gold}/>
          <rect x="40" y="14" width="85" height="85" rx="6" fill={page}/>
          <path d="M54 30h47" stroke="#f8a545" strokeWidth="6"/>
          <path d="M54 46h54M54 58h54M54 70h46M54 82h39" strokeWidth="3" stroke="#b6b7ae"/>
        </g>
        <g stroke="#284b80" transform="rotate(-6 95 62)">
          <path d="m114 78 25 30" strokeWidth="12"/>
          <path d="m120 84 19 24" strokeWidth="14" stroke="#b86122"/>
          <path d="m120 84 19 24" strokeWidth="11" stroke={orange}/>
          <path d="m122 83 17 21" strokeWidth="2.6" stroke="#ffce80"/>
          <circle cx="97" cy="58" r="31" fill="#5486c7" strokeWidth="1.7"/>
          <circle cx="97" cy="56" r="31" fill="#91bffd"/>
          <circle cx="97" cy="56" r="25" fill={glass} strokeWidth="1.6"/>
          <path d="M79 49q4-11 18-12" stroke="white" strokeWidth="4"/>
          <path d="m86 57 8 8 15-18" stroke="#148363" strokeWidth="5.5"/>
        </g>
      </g>}
      {kind === "export" && <g stroke="#b46527">
        <path d="M34 36 88 11l59 21v61l-56 23-57-20Z" fill="#de661c"/>
        <path d="m34 36 54-25 59 21-56 25Z" fill={gold}/>
        <path d="M34 36 91 57v59L34 96Z" fill={orange}/>
        <path d="m147 32-56 25v59l56-23Z" fill="#e86a20"/>
        <path d="M37 40 88 59M94 59l50-23" strokeWidth="2" stroke="#ffd98c"/>
        <path d="M58 25 75 17l60 20-18 8Z" fill="#fff0be" stroke="#d69b57"/>
        <path d="M117 45 135 37v23l-5-1-5 5-4-1-4 4Z" fill="#ffcc77" stroke="#b96828"/>
        <path d="M59 46V33m-4 6 4-6 4 6M66 49V36m-4 6 4-6 4 6" stroke="#b3681b" strokeWidth="2" transform="translate(40 -13)"/>
        <g transform="translate(45 54) skewY(20)">
          <rect width="34" height="28" rx="2" fill="#fffbee" stroke="#b87634"/>
          <path d="M5 6h12M5 11h23" stroke="#9c927d" strokeWidth="1.8"/>
          <path d="M6 16v8m3-8v8m2-8v8m4-8v8m4-8v8m2-8v8m4-8v8m3-8v8" stroke="#483932" strokeWidth="1.5"/>
        </g>
        <path d="M102 99v-9m6 6v-9m-8 15 11-5" stroke="#98440e" strokeWidth="2"/>
      </g>}
    </svg>
  );
}
