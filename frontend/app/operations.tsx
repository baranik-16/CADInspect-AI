'use client';

import { useCallback, useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { api, BASE, post } from '../lib/api';
import type { Dataset, Health, LocalDataset, Profile, Run, RuntimeInfo } from '../lib/api';
import { dateTime, fileSize, label, runCounts, states } from '../lib/workstation';
import { Badge, Empty, Fields, Icon, Loading, Message, Panel, RunProgress, StatusStrip } from './ui';

const profiles: { id: Profile; title: string; info: string }[] = [
    { id:'classical', title:'Classical', info:'Structural screening using OpenCV.' },
    { id:'adaptive', title:'Adaptive', info:'Budgeted LangGraph verification for uncertain regions.' },
    { id:'exhaustive', title:'Exhaustive', info:'Cached DINO and SAM evidence with provisional geometry.' },
];

export function DatasetsView({ datasets, online, onRefresh, onRun }: {
    datasets: Dataset[]; online: boolean; onRefresh: () => void; onRun: (run: Run) => void;
}) {
    const [files,setFiles]=useState<LocalDataset[]>();
    const [selectedId,setSelectedId]=useState('');
    const [profile,setProfile]=useState<Profile>('classical');
    const [device,setDevice]=useState('auto');
    const [budget,setBudget]=useState(12);
    const [geometry,setGeometry]=useState(false);
    const [references,setReferences]=useState<Record<string,string>>({});
    const [busy,setBusy]=useState('');
    const [error,setError]=useState('');
    const [receipt,setReceipt]=useState('');
    const [filesError,setFilesError]=useState('');
    const selected=datasets.find(item=>item.id===selectedId) ?? datasets[0];
    const loadFiles = useCallback(async (signal?: AbortSignal) => {
        try { setFiles(await api<LocalDataset[]>('/api/datasets/local',{signal})); setFilesError(''); }
        catch(error){ if(!signal?.aborted)setFilesError(String(error)); }
    },[]);
    useEffect(()=>{
        const controller=new AbortController();
        void loadFiles(controller.signal);
        return ()=>controller.abort();
    },[loadFiles, online]);

    async function register(filename: string, file?: File) {
        if (busy) return;
        setBusy(filename); setError(''); setReceipt('');
        try {
            if (file && !/\.zip$/i.test(file.name)) throw new Error('Select a ZIP archive.');
            if (file && file.size>256*1024*1024) throw new Error('Archive exceeds the 256 MiB upload limit.');
            const dataset=file ? await api<Dataset>('/api/datasets/upload?filename='+encodeURIComponent(filename),
                {method:'POST',headers:{'Content-Type':'application/zip'},body:file}) :
                await post<Dataset>('/api/datasets/register',{filename});
            setSelectedId(dataset.id); setReferences({}); setReceipt(`${dataset.name} is registered.`); onRefresh();
        } catch(error){ setError(String(error)); }
        finally{setBusy('');}
    }

    async function start(event: FormEvent) {
        event.preventDefault();
        if (!selected || busy || !online) return;
        setBusy('start'); setError(''); setReceipt('');
        try {
            const safeReferences=Object.fromEntries(Object.entries(references).filter(([id,photo])=>
                selected.inventory.some(assembly=>assembly.assembly_id===id && assembly.images.includes(photo))));
            const run=await post<Run>('/api/runs',{dataset_id:selected.id,profile,device,agent_budget:budget,geometry:profile==='exhaustive'||geometry,references:safeReferences});
            onRun(run);
        }catch(error){setError(String(error));}
        finally{setBusy('');}
    }

    return <>{error && <Message error>{error}</Message>}{receipt && <div className="confirmation" role="status"><Icon name="check" size={17}/>{receipt}</div>}
        <div className="datasets-layout">
            <div className="stack">
                <Panel title="Registered datasets" icon="database" action={<span className="mono muted">{datasets.length}</span>}>
                    {datasets.length ? <div className="dataset-list">{datasets.map(dataset =>
                        <div className="dataset-item" key={dataset.id}><button className="dataset-select" type="button" aria-pressed={selected?.id===dataset.id}
                            onClick={()=>{setSelectedId(dataset.id);setReferences({});}}><Icon name="database" size={18}/><span><strong>{dataset.name}</strong>
                                <small>{dataset.inventory.length} assemblies · {dataset.inventory.reduce((sum,item)=>sum+item.images.length,0)} images</small></span><Icon name="chevron" size={16}/></button>
                            {selected?.id===dataset.id && <div className="dataset-inventory">
                                {dataset.inventory.map(assembly=><details key={assembly.assembly_id}><summary>{assembly.assembly_id} <small>{assembly.images.length} images</small></summary>
                                    <p className="muted">{assembly.width} × {assembly.height} px · {assembly.components.length} mapped components</p>
                                    <ul>{assembly.images.map(image=><li className="mono" key={image}>{image}</li>)}</ul></details>)}
                            </div>}
                        </div>)}</div> : <Empty title="No registered datasets" icon="database">Register a local ZIP or upload an archive.</Empty>}
                </Panel>
                <Panel title="Local archive library" icon="box" action={<label className={`button file-picker ${busy||!online?'disabled':''}`}><Icon name="plus" size={15}/>Upload ZIP
                    <input className="sr-only" aria-label="Upload ZIP" type="file" accept=".zip,application/zip" disabled={!!busy||!online} onChange={e=>{
                        const input=e.currentTarget; const file=input.files?.[0];
                        if(file) void register(file.name,file); input.value='';
                    }} /></label>}>
                    {filesError ? <div className="panel-body"><Message error>{filesError} <button className="text-button" onClick={()=>void loadFiles()}>Retry</button></Message></div> :
                        files?.length ? <div className="dataset-list">{files.map(file=><div className="archive-row" key={file.filename}><Icon name="box" size={18}/>
                            <span><strong>{file.filename}</strong><small>{fileSize(file.bytes)}</small></span>
                            <button className="button compact" disabled={!!busy||!online} onClick={()=>void register(file.filename)}>{busy===file.filename?'Registering…':'Register'}</button></div>)}</div> :
                        files ? <Empty title="No local archives">Place a ZIP in the project datasets folder or upload one.</Empty> : <Loading label="Loading local archives…" />}
                </Panel>
            </div>
            <Panel title="Configure inspection" icon="scan">
                <form className="panel-body field-stack" onSubmit={start}>
                    <label>Dataset<select value={selected?.id ?? ''} onChange={e=>{setSelectedId(e.target.value);setReferences({});}} required>
                        {!datasets.length && <option value="">Register a dataset first</option>}
                        {datasets.map(dataset=><option key={dataset.id} value={dataset.id}>{dataset.name}</option>)}</select></label>
                    <fieldset className="profiles"><legend>Inspection profile</legend>{profiles.map(item=><label className="profile-option" key={item.id}>
                        <input type="radio" name="profile" value={item.id} checked={profile===item.id} onChange={()=>setProfile(item.id)} />
                        <span><strong>{item.title}</strong><small>{item.info}</small></span></label>)}</fieldset>
                    <div className="form-columns"><label>Compute device<select value={device} onChange={e=>setDevice(e.target.value)}>
                        <option value="auto">Auto</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>
                        <label>Agent budget<input type="number" min="0" max="100" step="1" disabled={profile!=='adaptive'} value={budget}
                            onChange={e=>setBudget(e.target.valueAsNumber || 0)} /></label></div>
                    <label className="checkbox"><input type="checkbox" checked={profile==='exhaustive'||geometry} disabled={profile==='exhaustive'} onChange={e=>setGeometry(e.target.checked)}/>Provisional geometry</label>
                    <details><summary>Optional reference photographs</summary><p className="muted">Choose a verified reference for each assembly. Leave blank for CAD-only inspection.</p>
                        <div className="field-stack">{selected?.inventory.map(assembly=><label key={assembly.assembly_id}>{assembly.assembly_id}
                            <select value={references[assembly.assembly_id] ?? ''} onChange={e=>setReferences(previous=>({...previous,[assembly.assembly_id]:e.target.value}))}>
                                <option value="">CAD only</option>{assembly.images.map(photo=><option key={photo}>{photo}</option>)}</select></label>)}</div></details>
                    <button className="button primary" disabled={!!busy||!online||!selected}><Icon name="scan" size={17}/>{busy==='start'?'Submitting…':'Start inspection'}</button>
                </form>
            </Panel>
        </div></>;
}

export function HistoryView({ runs, datasets, loading, onOpen }: { runs: Run[]; datasets: Dataset[]; loading: boolean; onOpen: (run: Run) => void }) {
    const [query,setQuery]=useState('');
    const [filter,setFilter]=useState('');
    const [first,setFirst]=useState('');
    const [second,setSecond]=useState('');
    const completed=runs.filter(run=>run.status==='completed');
    const primary=completed.find(run=>run.id===first);
    const secondary=completed.find(run=>run.id===second);
    const left=runCounts(primary), right=runCounts(secondary);
    const visible=runs.filter(run=>(!filter||run.status===filter) &&
        (run.id+' '+run.profile+' '+(datasets.find(dataset=>dataset.id===run.dataset_id)?.name??'')).toLowerCase().includes(query.trim().toLowerCase()));
    return <>
        <Panel title="Recorded inspections" icon="history" action={<span className="mono muted">{visible.length} / {runs.length}</span>}>
            <div className="filter-bar"><label className="search-input"><Icon name="search" size={16}/><input aria-label="Search runs" placeholder="Search run, profile or dataset…" value={query} onChange={e=>setQuery(e.target.value)}/></label>
                <select aria-label="Filter run status" value={filter} onChange={e=>setFilter(e.target.value)}><option value="">All statuses</option>
                    {['queued','running','completed','failed'].map(status=><option key={status} value={status}>{label(status)}</option>)}</select></div>
            {visible.length ? <div className="table-scroll"><table><thead><tr><th>Run</th><th>Dataset</th><th>Profile</th><th>Status</th><th>Progress</th><th>Created</th><th>Actions</th></tr></thead>
                <tbody>{visible.map(run=><tr key={run.id}><td className="mono">{run.id.slice(0,8)}</td><td className="filename">{datasets.find(item=>item.id===run.dataset_id)?.name ?? run.dataset_id.slice(0,8)}</td>
                    <td>{label(run.profile)}</td><td><Badge value={run.status}/></td><td>{run.progress && run.status!=='completed' ? <RunProgress run={run}/> : run.summary ? run.summary.length+' images' : label(run.stage)}</td>
                    <td className="muted">{dateTime(run.created_at)}</td><td><div className="row-actions"><button className="button compact" onClick={()=>onOpen(run)}>Open</button>
                        {run.status==='completed' && <button className="button compact secondary" title={`Compare run ${run.id.slice(0,8)}`} onClick={()=>{if(!first||first===run.id)setFirst(run.id);else setSecond(run.id);}}>Compare</button>}</div></td></tr>)}</tbody></table></div>
                : loading ? <Loading label="Loading runs…" /> : <Empty title="No matching runs" icon="history">Use another filter or start a new inspection.</Empty>}
        </Panel>
        <Panel title="Run comparison" icon="layers">
            <div className="panel-body"><div className="form-columns">{(['A','B'] as const).map(side=><label key={side}>Run {side}
                <select value={side==='A'?first:second} onChange={e=>side==='A'?setFirst(e.target.value):setSecond(e.target.value)}><option value="">Select completed run</option>
                    {completed.filter(run=>run.id!==(side==='A'?second:first)).map(run=><option key={run.id} value={run.id}>{label(run.profile)} · {run.id.slice(0,8)}</option>)}</select></label>)}</div>
                {primary&&secondary ? <>{primary.dataset_id!==secondary.dataset_id && <Message>These runs use different dataset snapshots. Compare counts with that difference in mind.</Message>}
                    <div className="comparison-distributions"><StatusStrip counts={left}/><StatusStrip counts={right}/></div>
                    <div className="table-scroll"><table><thead><tr><th>Prediction</th><th>Run A</th><th>Run B</th><th>Change</th></tr></thead><tbody>
                        {states.map(status=>{const a=left[status]??0,b=right[status]??0;return <tr key={status}><td><Badge value={status}/></td><td>{a}</td><td>{b}</td><td className="mono">{b-a>0?'+':''}{b-a}</td></tr>})}</tbody></table></div>
                    <p className="fine-print">Counts reflect saved decisions across the run images.</p></> :
                    <Empty title="Select two completed runs">Compare saved prediction distributions and inspect any differences in the studio.</Empty>}
            </div>
        </Panel>
    </>;
}

export function DiagnosticsView({ info, health, error, onRefresh }: { info: RuntimeInfo | null; health: Health | null; error: string; onRefresh: () => void }) {
    return <>
        <div className="diagnostic-actions"><a className="button" href={BASE+'/docs'} target="_blank" rel="noreferrer"><Icon name="external" size={15}/>Open API reference</a>
            <button className="button" onClick={onRefresh}><Icon name="refresh" size={15}/>Refresh diagnostics</button></div>
        {error && <Message error>{error}</Message>}
        <div className="diagnostic-grid">
            <Panel title="API connection" icon="health" action={<Badge value={health ? 'online' : 'offline'}/>}>
                <div className="panel-body"><Fields data={{ Endpoint:BASE, Version:health?.version, Storage:health?.storage, 'Inference workers':health?.worker_count }}/></div>
            </Panel>
            <Panel title="Compute & vision" icon="scan">
                <div className="panel-body">{info ? <Fields data={{ CUDA: info.gpu.available ? 'Available':'Unavailable', GPU:info.gpu.name,
                    VRAM:info.gpu.vram_bytes ? fileSize(info.gpu.vram_bytes) : null, 'Cached device':info.cached_device, 'Checkpoint policy':info.vision_policy,
                    'Vision encoder': info.vision_loaded?'Loaded':'Idle', 'SAM segmenter':info.sam_loaded?'Loaded':'Idle',
                    'Shadow model':info.shadow_model_exists?'Present':'Unavailable' }} /> : error ? <Empty title="Runtime details unavailable" /> : <Loading label="Checking runtime…" />}</div>
            </Panel>
            <Panel title="Installed packages" icon="box">
                {info ? <div className="table-scroll"><table><thead><tr><th>Package</th><th>Version</th></tr></thead><tbody>
                    {Object.entries(info.packages).map(([name,version])=><tr key={name}><td>{name}</td><td className="mono">{version ?? 'Unavailable'}</td></tr>)}</tbody></table></div>
                    : error ? <Empty title="Package information unavailable" /> : <Loading label="Loading package versions…" />}
            </Panel>
        </div>
    </>;
}
