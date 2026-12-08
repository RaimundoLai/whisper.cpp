const fs=require('fs');
const load=d=>{const m={};for(const l of fs.readFileSync(d+'/results.jsonl','utf8').split('\n').filter(Boolean)){const r=JSON.parse(l.replace(/^RESULT /,""));m[r.test]=r;}return m;};
const key=r=>!r?'-':!r.ok?('FAIL: '+(r.error||('crash exit '+r.exit))):(r.text||r.heard||(r.segments&&r.segments[0][2])||(r.status&&`${r.status} vocals rms ${r.vocals_path.rms} nan ${r.vocals_path.nan}`)||r.correctedTranscript||(r.head&&'emb '+r.head.join(','))||(r.nWords&&`${r.nWords} words, last ${JSON.stringify(r.last)}`));
const [a,b]=process.argv.slice(2).map(load);
for(const t of Object.keys(a)){const x=key(a[t]),y=key(b[t]);console.log(`${t.padEnd(20)} old ${String(a[t].sec).padStart(6)}s new ${String(b[t]?b[t].sec:'-').padStart(6)}s  ${x===y?'SAME':'DIFF'}  ${String(y).slice(0,110)}${x===y?'':'\n'+' '.repeat(22)+'old: '+String(x).slice(0,110)}`);}
