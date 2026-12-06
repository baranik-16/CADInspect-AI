'use client';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent, PointerEvent, ReactNode } from 'react';
import { api, post, BASE, imagePath, artifactUrl, tally, filterComponents, fmt, display } from '../lib/api';
import type { Dataset, Run, ImageRecord, ComponentDetail, Component, Data, Profile } from '../lib/api';
import Copilot from './copilot';
const tabs = ['Overview', 'Inspection', 'Datasets', 'Geometry', 'Agent activity', 'Experiments', 'History', 'Diagnostics', 'Copilot'] as const;
type Tab = typeof tabs[number];
const statuses = ['PRESENT', 'MISSING', 'ANOMALOUS', 'UNCERTAIN', 'NOT_VISIBLE'];
const labels: Record<string, string> = { PRESENT: 'Present', MISSING: 'Missing', ANOMALOUS: 'Anomalous', UNCERTAIN: 'Uncertain', NOT_VISIBLE: 'Not visible' };
function Tag({ value }: {
    value: string;
}) { return <span className={'tag ' + value.toLowerCase()}>{value.replaceAll('_', ' ')}</span>; }
function Panel({ title, meta, children }: {
    title: string;
    meta?: ReactNode;
    children: ReactNode;
}) { return <section className="panel"><div className="panelhead"><h2>{title}</h2>{meta}</div>{children}</section>; }
function KV({ data }: {
    data: Data | null | undefined;
}) { return !data ? <p className="muted empty">No evidence available.</p> : <dl className="kv">{Object.entries(data).map(([k, v]) => <div key={k}><dt>{k.replaceAll('_', ' ')}</dt><dd>{display(v)}</dd></div>)}</dl>; }
function GridTable({ rows }: {
    rows: Data[] | null | undefined;
}) { if (!rows?.length)
    return <p className="empty muted">No records available.</p>; const keys = Object.keys(rows[0]); return <div className="tablewrap"><table><thead><tr>{keys.map(k => <th key={k}>{k.replaceAll('_', ' ')}</th>)}</tr></thead><tbody>{rows.map((r, i) => <tr key={i}>{keys.map(k => <td key={k}>{display(r[k])}</td>)}</tr>)}</tbody></table></div>; }
interface ViewportProps {
    title: string;
    original: string;
    annotated?: string;
    opacity: number;
    zoom: number;
    pan: {x:number;y:number};
    onPan: (p:{x:number;y:number})=>void;
    selected?: Component;
    box?: number[];
    shift?: number[];
}
async function saveImage(url:string,name:string) {
    const response=await fetch(url);
    if(!response.ok)throw new Error(`Image export failed: HTTP ${response.status}`);
    const objectUrl=URL.createObjectURL(await response.blob());
    try {
        const a=document.createElement('a');
        a.href=objectUrl;a.download=name;document.body.appendChild(a);a.click();a.remove();
    } finally {setTimeout(()=>URL.revokeObjectURL(objectUrl),1000);}
}
function Viewport({title,original,annotated,opacity,zoom,pan,onPan,selected,box,shift=[0,0]}:ViewportProps) {
    const [size,setSize]=useState({w:0,h:0});
    const [error,setError]=useState('');
    const root=useRef<HTMLDivElement>(null);
    const drag=useRef<{x:number;y:number;px:number;py:number}|null>(null);
    const start=(e:PointerEvent<HTMLDivElement>)=>{
        if(e.button!==0)return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current={x:e.clientX,y:e.clientY,px:pan.x,py:pan.y};
    };
    return <div className="view" ref={root}>
        <div className="viewlabel"><span>{title}</span><div className="viewactions">
            <button onClick={()=>{if(document.fullscreenElement)void document.exitFullscreen().catch(e=>setError(String(e)));else void root.current?.requestFullscreen().catch(e=>setError(String(e)))}}>Fullscreen</button>
            <button disabled={!annotated} onClick={()=>{if(annotated)void saveImage(annotated,title.toLowerCase().replaceAll(' ','_')+'_inspection.png').catch(e=>setError(String(e)))}}>Export</button>
            <a href={original} target="_blank" rel="noreferrer">Original ↗</a>
        </div></div>
        {error&&<p className="hint" role="alert">{error}</p>}
        <div className="viewport" aria-label={title+' viewport'} tabIndex={0} onKeyDown={e=>{
            const delta:Record<string,number[]>={ArrowLeft:[-20,0],ArrowRight:[20,0],ArrowUp:[0,-20],ArrowDown:[0,20]};
            if(delta[e.key]){e.preventDefault();onPan({x:pan.x+delta[e.key][0],y:pan.y+delta[e.key][1]});}
        }} onPointerDown={start} onPointerMove={e=>{
            if(drag.current)onPan({x:drag.current.px+e.clientX-drag.current.x,y:drag.current.py+e.clientY-drag.current.y});
        }} onPointerUp={()=>drag.current=null} onPointerCancel={()=>drag.current=null}>
            <div className="imageplane" style={{width:size.w&&size.h?`min(100%, calc(var(--view-height) * ${size.w/size.h}))`:'100%',transform:`translate(${pan.x}px,${pan.y}px) scale(${zoom})`}}>
                <img draggable={false} src={original} alt={title} onError={()=>setError('Original image unavailable')} onLoad={e=>{setSize({w:e.currentTarget.naturalWidth,h:e.currentTarget.naturalHeight});setError('')}}/>
                {annotated&&<img className="annotation" draggable={false} src={annotated} alt="" aria-hidden="true" style={{opacity}} onError={()=>setError('Annotation image unavailable')}/>}
                {box&&size.w>0&&selected&&<svg className="mark" viewBox={`0 0 ${size.w} ${size.h}`} aria-label={`Expected location of component ${selected.stencil_id}`}>
                    <rect x={box[0]+shift[0]} y={box[1]+shift[1]} width={box[2]} height={box[3]} fill="none" stroke="#ffc45e" strokeWidth="3" vectorEffect="non-scaling-stroke" strokeDasharray="7 4"/>
                </svg>}
            </div>
        </div>
    </div>;
}
export default function Workstation() {
    const [tab, setTab] = useState<Tab>('Overview');
    const [health, setHealth] = useState<Data | null>(null);
    const [system, setSystem] = useState<Data | null>(null);
    const [datasets, setDatasets] = useState<Dataset[]>([]);
    const [local, setLocal] = useState<{
        filename: string;
        bytes: number;
    }[]>([]);
    const [runs, setRuns] = useState<Run[]>([]);
    const [runId, setRunId] = useState('');
    const [imageId, setImageId] = useState('');
    const [image, setImage] = useState<ImageRecord | null>(null);
    const [artifacts, setArtifacts] = useState<string[]>([]);
    const [componentId, setComponentId] = useState<number | null>(null);
    const [detail, setDetail] = useState<ComponentDetail | null>(null);
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const [bench, setBench] = useState<Record<string, Data[] | null>>({});
    const [benchKey, setBenchKey] = useState('agent');
    const [datasetId, setDatasetId] = useState('');
    const [profile, setProfile] = useState<Profile>('exhaustive');
    const [device, setDevice] = useState('auto');
    const [budget, setBudget] = useState(12);
    const [geometry, setGeometry] = useState(true);
    const [query, setQuery] = useState('');
    const [filter, setFilter] = useState('ALL');
    const [overlay, setOverlay] = useState(true);
    const [opacity,setOpacity]=useState(1);
    const [sort,setSort]=useState('id');
    const [referenceMap,setReferenceMap]=useState<Record<string,string>>({});
    const [zoom, setZoom] = useState(1);
    const [pan, setPan] = useState({ x: 0, y: 0 });
    const [reviewer, setReviewer] = useState('');
    const [decision, setDecision] = useState('UNCERTAIN');
    const [note, setNote] = useState('');
    const [reviewVersion, setReviewVersion] = useState(0);
    const refreshLock = useRef(false);
    const run = runs.find(r => r.id === runId);
    const path = runId && imageId ? imagePath(runId, imageId) : '';
    const refresh = useCallback(async () => { if (refreshLock.current)
        return; refreshLock.current = true; try {
        const [h, d, r] = await Promise.all([api<Data>('/api/health'), api<Dataset[]>('/api/datasets'), api<Run[]>('/api/runs')]);
        setHealth(h);
        setDatasets(d);
        setRuns(r);
        setDatasetId(old => old || d[0]?.id || '');
        setRunId(old => r.some(x => x.id === old) ? old : (r.find(x => x.status === 'completed') || r[0])?.id || '');
    }
    catch (e) {
        setHealth(null);
        setError(String(e));
    }
    finally {
        refreshLock.current = false;
    } }, []);
    useEffect(() => { void refresh(); const timer = setInterval(() => void refresh(), 4000); return () => clearInterval(timer); }, [refresh]);
    useEffect(() => { if (tab === 'Datasets')
        api<typeof local>('/api/datasets/local').then(setLocal).catch(e => setError(String(e))); if (tab === 'Diagnostics')
        api<Data>('/api/system').then(setSystem).catch(e => setError(String(e))); if (tab === 'Experiments')
        api<typeof bench>('/api/benchmarks').then(setBench).catch(e => setError(String(e))); }, [tab]);
    useEffect(() => { setImageId(old => run?.summary?.some(s => s.image_id === old) ? old : run?.summary?.[0]?.image_id || ''); }, [runId, run?.status]);
    useEffect(() => { let live = true; setImage(null); setArtifacts([]); setComponentId(null); setNote(''); setDetail(null); setZoom(1); setPan({ x: 0, y: 0 }); if (path && run?.status === 'completed')
        Promise.all([api<ImageRecord>(path), api<string[]>(path + '/artifacts')]).then(([r, a]) => { if (live) {
            setImage(r);
            setArtifacts(a);
        } }).catch(e => { if (live)
            setError(String(e)); }); return () => { live = false; }; }, [path, run?.status]);
    useEffect(() => { let live = true; setDetail(null); if (path && componentId !== null)
        api<ComponentDetail>(path + '/components/' + componentId).then(d => { if (live)
            setDetail(d); }).catch(e => { if (live)
            setError(String(e)); }); return () => { live = false; }; }, [path, componentId, reviewVersion]);
    const rows = image?.report.components || [];
    const counts = useMemo(() => tally(rows), [rows]);
    const visibleRows = filterComponents(rows, query, filter).sort((a,b)=>sort==='name'?a.name.localeCompare(b.name):sort==='status'?a.status.localeCompare(b.status)||a.stencil_id-b.stencil_id:a.stencil_id-b.stencil_id);
    const selected = rows.find(r => r.stencil_id === componentId);
    const bbox = selected?.evidence?.bbox_xywh;
    const box = image?.report.alignment?.accepted === true && selected?.visibility!=='NOT_VISIBLE' && Array.isArray(bbox) && bbox.length === 4 && bbox.every(v => typeof v === 'number') ? bbox as number[] : undefined;
    async function action(fn: () => Promise<void>) { if (busy)
        return; setBusy(true); setError(''); try {
        await fn();
    }
    catch (e) {
        setError(String(e));
    }
    finally {
        setBusy(false);
    } }
    const chooseRun = (id: string) => { setRunId(id); setTab('Inspection'); };
    const submit = (e: FormEvent) => { e.preventDefault(); void action(async () => { const r = await post<Run>('/api/runs', { dataset_id: datasetId, profile, device, agent_budget: budget, geometry: profile === 'exhaustive' || geometry, references:Object.fromEntries(Object.entries(referenceMap).filter(([key,value])=>value&&datasets.find(d=>d.id===datasetId)?.inventory.some(a=>a.assembly_id===key&&a.images.includes(value)))) }); setRuns(old => [r, ...old]); setRunId(r.id); setTab('Inspection'); await refresh(); }); };
    const review = (e: FormEvent) => { e.preventDefault(); void action(async () => { if (componentId === null)
        return; const p = path + '/components/' + componentId; await post(p + '/reviews', { decision, reviewer: reviewer.trim(), note: note.trim() }); setReviewVersion(v => v + 1); setNote(''); }); };
    const chartField = ({ fusion: 'RuntimeSeconds', ml: 'MeanMissingF1', agent: 'RuntimeSeconds', geometry: 'ProvisionalMeasurements', synthetic_geometry: 'mean_centroid_error_px', rl: 'MeanMissingF1', real_review: 'missing_f1' } as Record<string, string>)[benchKey];
    const chartRows = (bench[benchKey] || []).filter(r => r[chartField] !== null && r[chartField] !== undefined && r[chartField] !== '' && Number.isFinite(Number(r[chartField])));
    const chartMax = Math.max(1, ...chartRows.map(r => Number(r[chartField])));
    const selectedArtifact = artifacts.filter(a => componentId !== null && (a.startsWith(`vision/${componentId}/`) || a === `geometry/${componentId}_geometry.png`));
    const history = <div className="tablewrap"><table><thead><tr><th>Run</th><th>Profile</th><th>Status</th><th>Stage</th><th>Created</th><th /></tr></thead><tbody>{runs.map(r => <tr key={r.id}><td className="mono">{r.id.slice(0, 12)}</td><td>{r.profile}</td><td><Tag value={r.status}/></td><td>{r.stage}</td><td>{new Date(r.created_at).toLocaleString()}</td><td><button onClick={() => chooseRun(r.id)}>Open</button></td></tr>)}</tbody></table>{!runs.length && <p className="empty muted">No inspection runs yet.</p>}</div>;
    const selector = <div className="toolbar"><label>Run<select value={runId} onChange={e => setRunId(e.target.value)}><option value="">Select run</option>{runs.map(r => <option key={r.id} value={r.id}>{r.profile} · {r.id.slice(0, 8)} · {r.status}</option>)}</select></label><label>Image<select value={imageId} onChange={e => setImageId(e.target.value)} disabled={run?.status !== 'completed'}><option value="">Select image</option>{run?.summary?.map(s => <option key={s.image_id} value={s.image_id}>{s.assembly_id} / {s.image}</option>)}</select></label>{run && <Tag value={run.status}/>}<button onClick={() => void refresh()}>Refresh</button>{run?.status === 'completed' && <a className="button" href={`${BASE}/api/runs/${runId}/report`} target="_blank" rel="noreferrer">JSON report ↗</a>}</div>;
    const metrics = <div className="metrics">{statuses.map(s => <div className="metric" key={s}><span>{labels[s]}</span><strong className={s.toLowerCase()}>{image ? counts[s] || 0 : '—'}</strong></div>)}</div>;
    return <div className="shell"><aside className="sidebar"><div className="brand"><span className="brandmark">◫</span><div>CADInspect <b>AI</b><small>QUALITY ENGINEERING</small></div></div><div className="navlabel">WORKSPACE</div><nav>{tabs.map((t, i) => <button key={t} className={tab === t ? 'active' : ''} onClick={() => setTab(t)}><span className="navnum">{String(i + 1).padStart(2, '0')}</span>{t}</button>)}</nav><div className="sidebarfoot"><span className={health ? 'online' : 'offline'}>●</span> {health ? 'API connected' : 'API offline'}<small>Local workstation · v0.8</small></div></aside><main><header><div><div className="eyebrow">CAD-GUIDED VISUAL INSPECTION / {tab.toUpperCase()}</div><h1>{tab === 'Inspection' ? 'Inspection workstation' : tab}</h1></div><button className="primary" onClick={() => setTab('Datasets')}>+ New inspection</button></header>{error && <div className="error" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
 {tab === 'Overview' && <><div className="metrics"><div className="metric"><span>Registered datasets</span><strong>{health ? datasets.length : '—'}</strong></div><div className="metric"><span>Completed runs</span><strong>{health ? runs.filter(r => r.status === 'completed').length : '—'}</strong></div><div className="metric"><span>Outstanding jobs</span><strong>{health ? runs.filter(r => ['queued', 'running'].includes(r.status)).length : '—'}</strong></div><div className="metric"><span>Failed runs</span><strong>{health ? runs.filter(r => r.status === 'failed').length : '—'}</strong></div></div><Panel title="Inspection history" meta={<button onClick={() => setTab('History')}>All runs</button>}>{history}</Panel><Panel title="Operating profiles"><div className="profiles">{(['classical', 'adaptive', 'exhaustive'] as const).map(p => <article key={p}><h3>{p}</h3><p>{{ classical: 'Structural screening using OpenCV.', adaptive: 'Budget-aware LangGraph verification with experimental ML.', exhaustive: 'Full neural evidence and provisional geometry.' }[p]}</p><button onClick={() => { setProfile(p); setTab('Datasets'); }}>Configure</button></article>)}</div></Panel></>}
 {tab === 'Datasets' && <><Panel title="Dataset library" meta={<span className="muted">Validated ZIP snapshots</span>}><div className="body"><div className="toolbar"><label>Upload ZIP<input type="file" accept=".zip" disabled={busy} onChange={e => { const f = e.target.files?.[0]; if (f)
        void action(async () => { const d = await api<Dataset>('/api/datasets/upload?filename=' + encodeURIComponent(f.name), { method: 'POST', headers: { 'Content-Type': 'application/zip' }, body: f }); setDatasetId(d.id); await refresh(); }); e.target.value = ''; }}/></label></div>{local.map(f => <div className="libraryrow" key={f.filename}><span>{f.filename}<small>{(f.bytes / 1048576).toFixed(1)} MiB</small></span><button disabled={busy} onClick={() => void action(async () => { const d = await post<Dataset>('/api/datasets/register', { filename: f.filename }); setDatasetId(d.id); await refresh(); })}>Register</button></div>)}{datasets.map(d => <details key={d.id} open={d.id === datasetId}><summary>{d.name} · {d.inventory.length} assemblies</summary><p className="mono muted">{d.id}</p>{d.inventory.map(a => <div key={a.assembly_id} className="libraryrow"><span>{a.assembly_id}<small>{a.width} × {a.height} · {a.components.length} components · {a.images.length} photographs</small></span></div>)}</details>)}</div></Panel><Panel title="Configure inspection"><form className="body formgrid" onSubmit={submit}><label>Dataset<select required value={datasetId} onChange={e => {setDatasetId(e.target.value);setReferenceMap({})}}><option value="">Select dataset</option>{datasets.map(d => <option value={d.id} key={d.id}>{d.name}</option>)}</select></label><label>Profile<select value={profile} onChange={e => setProfile(e.target.value as Profile)}>{['classical', 'adaptive', 'exhaustive'].map(p => <option key={p}>{p}</option>)}</select></label><label>Device<select value={device} onChange={e => setDevice(e.target.value)}>{['auto', 'cpu', 'cuda'].map(p => <option key={p}>{p}</option>)}</select></label><label>Agent budget<input type="number" min="0" max="100" step="1" value={budget} disabled={profile !== 'adaptive'} onChange={e => setBudget(Number(e.target.value))}/></label><label className="check"><input type="checkbox" checked={profile === 'exhaustive' || geometry} disabled={profile === 'exhaustive'} onChange={e => setGeometry(e.target.checked)}/>Provisional geometry</label><details className="referenceconfig"><summary>Optional reference photograph</summary><p className="muted">Leave blank for the required CAD-only assignment mode. A reference must be independently verified.</p>{datasets.find(d=>d.id===datasetId)?.inventory.map(a=><label key={a.assembly_id}>{a.assembly_id}<select value={referenceMap[a.assembly_id]||''} onChange={e=>setReferenceMap(old=>({...old,[a.assembly_id]:e.target.value}))}><option value="">CAD only</option>{a.images.map(name=><option key={name}>{name}</option>)}</select></label>)}</details><p className="muted">No calibrated dimensions. Submission creates a new run; existing runs can be opened in History.</p><button className="primary" disabled={busy || !datasetId || !health}> {busy ? 'Submitting…' : 'Start inspection'} </button></form></Panel></>}
 {(['Inspection', 'Geometry', 'Agent activity'] as Tab[]).includes(tab) && <>{selector}{run?.status === 'failed' && <div className="error">{run.error || 'Inspection failed'}</div>}{run && ['queued', 'running'].includes(run.status) && <Panel title="Inspection in progress"><p className="empty">Current stage: {run.stage}. Status refreshes automatically.</p></Panel>}{!image && run?.status === 'completed' && <p className="empty muted">Loading image evidence…</p>}{!run && <p className="empty muted">Select a completed run or register a dataset.</p>}</>}
 {tab === 'Inspection' && image && <>{metrics}<Panel title={image.report.image} meta={<Tag value={image.report.overall}/>}><div className="toolbar"><label className="check"><input type="checkbox" checked={overlay} onChange={e => setOverlay(e.target.checked)}/>Annotations</label><label>Overlay opacity <input type="range" min="0" max="1" step="0.05" value={opacity} disabled={!overlay} onChange={e=>setOpacity(Number(e.target.value))}/></label><label>Linked zoom <input type="range" min="1" max="4" step="0.1" value={zoom} onChange={e => setZoom(Number(e.target.value))}/></label><span className="mono">{zoom.toFixed(1)}×</span><button onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}>Fit</button><span className="muted">Drag either image to pan both</span></div><div className="viewgrid">{(['cad', 'real'] as const).map(kind => { const name = `${kind}_original.png`; const ann=`${kind}_inspection.png`; return artifacts.includes(name) ? <Viewport key={path+kind} title={kind === 'cad' ? 'CAD reference' : 'Physical image'} original={artifactUrl(path,name)} annotated={artifacts.includes(ann)?artifactUrl(path,ann):undefined} opacity={overlay?opacity:0} zoom={zoom} pan={pan} onPan={setPan} selected={selected} box={box} shift={kind === 'cad' ? [-Number(image.report.alignment?.dx || 0), -Number(image.report.alignment?.dy || 0)] : [0, 0]}/> : <p key={kind} className="empty">Image unavailable</p>; })}</div><p className="hint">Overlays show projected expected locations, not independently verified object boundaries. Amber dashed rectangle marks the selected expected region. Annotation opacity blends the existing annotated PNG with the original; observed candidate masks are available in the evidence inspector.</p></Panel><div className="workgrid"><Panel title="Component explorer" meta={<span className="mono muted">{visibleRows.length} / {rows.length}</span>}><div className="toolbar"><input aria-label="Search components" placeholder="Search ID or component…" value={query} onChange={e => setQuery(e.target.value)}/><select aria-label="Filter status" value={filter} onChange={e => setFilter(e.target.value)}><option value="ALL">All statuses</option>{statuses.map(s => <option key={s}>{s}</option>)}</select><select aria-label="Sort components" value={sort} onChange={e=>setSort(e.target.value)}><option value="id">Sort: ID</option><option value="name">Sort: name</option><option value="status">Sort: status</option></select></div><div className="tablewrap components"><table><thead><tr><th>ID</th><th>Component / category</th><th>Visibility</th><th>Status</th></tr></thead><tbody>{visibleRows.map(r => <tr className={componentId === r.stencil_id ? 'selected' : ''} key={r.stencil_id}><td>{r.stencil_id}</td><td><button className="textbutton" onClick={() => { setComponentId(r.stencil_id); setNote(''); setDecision('UNCERTAIN'); }}>{r.name}</button><small>{display(r.evidence?.category)}</small></td><td>{r.visibility}</td><td><Tag value={r.status}/></td></tr>)}</tbody></table></div></Panel><Panel title="Evidence inspector" meta={selected && <span className="mono">#{selected.stencil_id}</span>}>{!selected ? <p className="empty muted">Select a component to inspect its evidence and record a review.</p> : <div className="body"><h3>{selected.name}</h3><Tag value={selected.status}/><p>{selected.reason}</p><KV data={{presence:selected.presence,visibility:selected.visibility,anomaly:selected.anomaly,position:selected.position,dimension:selected.dimension}}/>{[['Classical evidence', selected.evidence], ['Neural evidence', selected.vision], ['Fusion', selected.fusion], ['Agent verification', selected.agent], ['Geometry', detail?.geometry]].map(([title, data]) => <details key={String(title)}><summary>{String(title)}</summary><KV data={data as Data | undefined}/></details>)}<div className="evidencegrid">{selectedArtifact.map(a => <a key={a} href={artifactUrl(path, a)} target="_blank" rel="noreferrer"><img loading="lazy" alt={a} src={artifactUrl(path, a)}/><small>{a.split('/').pop()}</small></a>)}</div><h3>Human review</h3><p className="muted">Append-only; machine prediction stays unchanged.</p><form onSubmit={review} className="reviewform"><input aria-label="Reviewer" required maxLength={100} placeholder="Reviewer name" value={reviewer} onChange={e => setReviewer(e.target.value)}/><select aria-label="Review decision" value={decision} onChange={e => setDecision(e.target.value)}>{['PRESENT', 'MISSING', 'UNCERTAIN', 'NOT_ASSESSABLE'].map(d => <option key={d}>{d}</option>)}</select><textarea aria-label="Review note" required maxLength={2000} placeholder="Independent visual evidence…" value={note} onChange={e => setNote(e.target.value)}/><button disabled={busy || !detail || !reviewer.trim() || !note.trim()}>Record review</button></form>{detail?.reviews.map(r => <div className="review" key={r.id}><Tag value={r.decision}/><p>{r.note}</p><small>{r.reviewer} · {new Date(r.created_at).toLocaleString()}</small></div>)}</div>}</Panel></div></>}
 {tab === 'Geometry' && image && <Panel title="Provisional dimensional screening" meta={<span className="muted">Pixels / relative ratios</span>}><p className="hint">Candidate identity and physical calibration unverified. Screening flags are not certified tolerance decisions.</p><div className="tablewrap"><table><thead><tr><th>ID</th><th>Component</th><th>State</th><th>Displacement px</th><th>Diameter ratio</th><th>Position limit px</th><th>Position</th><th>Size</th><th>Overlay</th></tr></thead><tbody>{image.geometry?.map(g => <tr key={g.stencil_id}><td>{g.stencil_id}</td><td>{g.name}</td><td><Tag value={g.geometry_state}/></td><td>{fmt(g.displacement_px)}</td><td>{fmt(g.equivalent_diameter_ratio, 3)}</td><td>{fmt(g.position_screen_px)}</td><td>{display(g.position_flag)}</td><td>{display(g.size_flag)}</td><td>{artifacts.includes(`geometry/${g.stencil_id}_geometry.png`) && <a href={artifactUrl(path, `geometry/${g.stencil_id}_geometry.png`)} target="_blank" rel="noreferrer">Open ↗</a>}</td></tr>)}</tbody></table>{!image.geometry?.length && <p className="empty muted">Geometry not requested or unavailable.</p>}</div></Panel>}
 {tab === 'Agent activity' && image && <Panel title="Verification trace">{image.trace ? <><div className="body"><KV data={Object.fromEntries(Object.entries(image.trace).filter(([k]) => k !== 'trace'))}/></div><GridTable rows={Array.isArray(image.trace.trace) ? image.trace.trace as Data[] : null}/></> : <p className="empty muted">No agent trace. Select an adaptive run.</p>}<details><summary>Assembly relationships</summary>{image.graph ? <><h3>Nodes</h3><GridTable rows={Array.isArray(image.graph.nodes) ? image.graph.nodes as Data[] : null}/><h3>Relationships</h3><GridTable rows={Array.isArray(image.graph.edges) ? image.graph.edges as Data[] : null}/></> : <p className="muted">No graph data available.</p>}</details></Panel>}
 {tab === 'Experiments' && <Panel title="Measured research results" meta={<select aria-label="Experiment" value={benchKey} onChange={e => setBenchKey(e.target.value)}>{['fusion', 'ml', 'agent', 'geometry', 'synthetic_geometry', 'rl', 'real_review'].map(k => <option key={k}>{k}</option>)}</select>}><p className="hint">Historical CLI experiments. Synthetic scores are not real-world accuracy. Coverage is not accuracy. Single-run timings are not controlled benchmarks.</p><div className="body chart"><h3>{chartField.replace(/([a-z])([A-Z])/g, '$1 $2').replaceAll('_', ' ')}</h3>{chartRows.map((r, i) => <div className="chartrow" key={i}><span>{display(r.Experiment || r.defect || r.profile || `${r.Configuration} / ${r.Model || r.Policy}`)}</span><div className="bartrack"><div style={{ width: `${Math.max(0, Number(r[chartField])) / chartMax * 100}%` }}/></div><b>{Number(r[chartField]).toFixed(3)}</b></div>)}</div><GridTable rows={bench[benchKey]}/></Panel>}
 {tab === 'History' && <Panel title="Persistent run history">{history}</Panel>}
 {tab === 'Diagnostics' && <Panel title="Runtime diagnostics" meta={<button onClick={() => api<Data>('/api/system').then(setSystem).catch(e => setError(String(e)))}>Refresh</button>}><div className="body"><KV data={system}/><p className="muted">Backend: {BASE}. Local single-user application; no authentication or public deployment.</p><a href={BASE + '/docs'} target="_blank" rel="noreferrer">Open API documentation ↗</a></div></Panel>}
 {tab === 'Copilot' && <Copilot runs={runs} runId={runId} imageId={imageId}/>}
 <footer>CADInspect AI / Research workstation <span>Machine predictions require independent validation · Not certified metrology</span></footer></main></div>;
}
