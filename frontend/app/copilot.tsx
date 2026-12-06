'use client';
import { useState } from 'react';
import { post } from '../lib/api';
import type { Run } from '../lib/api';
type Reply = {answer:string;route:string;mode:string;warnings:string[];sources:{source:string;text:string}[]};
export default function Copilot({runs,runId,imageId}:{runs:Run[];runId:string;imageId:string}) {
    const [scope,setScope]=useState(runId);
    const [photo,setPhoto]=useState(imageId);
    const [compare,setCompare]=useState('');
    const [component,setComponent]=useState('');
    const [question,setQuestion]=useState('');
    const [mode,setMode]=useState('offline');
    const [reply,setReply]=useState<Reply|null>(null);
    const [error,setError]=useState('');
    const [busy,setBusy]=useState(false);
    const completed=runs.filter(r=>r.status==='completed');
    const selected=completed.find(r=>r.id===scope);
    return <section className="panel"><div className="panelhead"><h2>Inspection copilot</h2><span className="muted">Read-only / evidence grounded</span></div><div className="body">
        <p className="hint">Select an exact run and image for component questions. Local model mode selects document excerpts only; numerical facts always come from stored records.</p>
        <form className="reviewform copilotform" onSubmit={async e=>{e.preventDefault();if(busy)return;setBusy(true);setError('');setReply(null);try{setReply(await post<Reply>('/api/copilot/ask',{question,run_id:selected?.id||null,image_id:photo||null,component_id:component?Number(component):null,compare_run_id:/\b(compare|comparison|versus|vs|difference)\b/i.test(question)?compare||null:null,mode}));}catch(e){setError(String(e));}finally{setBusy(false);}}}>
        <div className="formgrid"><label>Run<select value={scope} onChange={e=>{setScope(e.target.value);setPhoto('');setCompare('');setComponent('');}}><option value="">Documentation only</option>{completed.map(r=><option key={r.id} value={r.id}>{r.profile} / {r.id.slice(0,12)}</option>)}</select></label>
        <label>Image<select value={photo} disabled={!selected} onChange={e=>{setPhoto(e.target.value);setComponent('');}}><option value="">No image selected</option>{selected?.summary?.map(i=><option key={i.image_id} value={i.image_id}>{i.assembly_id} / {i.image}</option>)}</select></label>
        <label>Component stencil ID (optional)<input type="number" min="1" max="255" value={component} onChange={e=>setComponent(e.target.value)}/></label>
        <label>Compare with run (optional)<select value={compare} disabled={!selected} onChange={e=>setCompare(e.target.value)}><option value="">No comparison</option>{completed.filter(r=>r.id!==scope).map(r=><option key={r.id} value={r.id}>{r.profile} / {r.id.slice(0,12)}</option>)}</select></label>
        <label>Retrieval mode<select value={mode} onChange={e=>setMode(e.target.value)}><option value="offline">Offline evidence retrieval</option><option value="local">Local LLM excerpt selection</option></select></label>
        </div><div className="toolbar">{['Which components are missing?','Why was component 8 classified as uncertain?','Largest positional deviation','What actions did the agent perform?','What equipment is required for millimetre measurements?'].map(q=><button type="button" key={q} onClick={()=>{setQuestion(q);setCompare('');setComponent('');}}>{q}</button>)}</div>
        <label style={{display:"grid",gap:8}}>Question<textarea required minLength={3} maxLength={1000} value={question} onChange={e=>setQuestion(e.target.value)} style={{width:"100%",minHeight:110}} placeholder="Ask about the selected inspection…"/></label>
        <button className="primary" disabled={busy||question.trim().length<3}>{busy?'Retrieving evidence…':'Ask copilot'}</button></form>
        {error&&<p role="alert" className="error">{error}</p>}
        {reply&&<div aria-live="polite" style={{marginTop:20}}><h3>Evidence response</h3><p className="muted">{reply.route} / {reply.mode}</p><div style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{reply.answer}</div>{reply.warnings.map((w,i)=><p className="hint" key={i}>{w}</p>)}<h3>Sources</h3>{reply.sources.map((s,i)=><details key={i}><summary>[{i+1}] {s.source}</summary><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere',fontSize:'12px'}}>{s.text}</pre></details>)}</div>}
    </div></section>;
}
