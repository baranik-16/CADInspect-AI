'use client';

import { useState } from 'react';
import { artifactUrl, display, fmt } from '../lib/api';
import type { AgentTrace, Benchmarks, Component, Data, Dataset, Geometry, Health, ImageRecord, Run, RuntimeInfo } from '../lib/api';
import { dateTime, label, metricNumber, runCounts } from '../lib/workstation';
import { Badge, Empty, Fields, Icon, Loading, Message, Panel, StatusStrip } from './ui';

export function Overview({ runs, datasets, health, system, benchmarks, loading, onOpen, onHistory, onResearch }: {
    runs: Run[]; datasets: Dataset[]; health: Health | null; system: RuntimeInfo | null; benchmarks: Benchmarks | null;
    loading: boolean; onOpen: (run: Run) => void; onHistory: () => void; onResearch: () => void;
}) {
    const completed = runs.filter(run => run.status === 'completed');
    const [featuredId, setFeaturedId] = useState('');
    const featured = completed.find(run => run.id === featuredId) ?? completed[0];
    const preview = featured?.summary?.find(image => image.counts.MISSING) ?? featured?.summary?.[0];
    const counts = runCounts(featured);
    const total = Object.values(counts).reduce((sum,count) => sum + count,0);
    const measured = ['PRESENT','MISSING','ANOMALOUS'].reduce((sum,key) => sum+(counts[key] ?? 0),0);
    const inventory = datasets.flatMap(dataset => dataset.inventory);
    const data = benchmarks?.agent ?? [];
    const timeRows = data.filter(row => metricNumber(row.RuntimeSeconds) !== undefined).slice(0,7);
    return <div className="overview-content">
        <div className="overview-metrics">
            {[['Completed runs', completed.length, 'scan'],['Active jobs', runs.filter(run=>run.status==='queued'||run.status==='running').length, 'clock'],
              ['Registered datasets',datasets.length,'database'],['Source images',inventory.reduce((sum,item)=>sum+item.images.length,0),'layers']].map(([text,value,icon]) =>
              <div className="overview-metric" key={String(text)}><Icon name={icon as 'scan' | 'clock' | 'database' | 'layers'} /><span>{text}</span><strong>{loading ? '—' : value}</strong></div>)}
        </div>
        <div className="overview-grid">
            <Panel title="Inspection results" icon="scan" action={featured && <select aria-label="Overview inspection run" value={featured.id} onChange={e=>setFeaturedId(e.target.value)}>
                {completed.map(run=><option value={run.id} key={run.id}>{label(run.profile)} · {run.id.slice(0,8)}</option>)}</select>}>
                {featured ? <div className="featured">
                    <div className="featured-main"><Badge value={featured.status}/><h3>{label(featured.profile)} inspection</h3>
                        <p>{featured.summary?.length ?? 0} images <span>·</span> {dateTime(featured.created_at)}</p>
                        <div className="coverage"><strong>{total ? (100*measured/total).toFixed(1)+'%' : '—'}</strong><div>Decisive coverage<small>{measured} / {total} component predictions</small></div></div>
                        <StatusStrip counts={counts}/>
                        <button className="button primary" onClick={()=>onOpen(featured)}><Icon name="scan" size={16}/>Open inspection<Icon name="arrow" size={16}/></button>
                    </div>
                    {preview && <div className="featured-photo">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={artifactUrl('/api/runs/'+featured.id+'/images/'+preview.image_id,'real_inspection.png')} alt="Physical image from the selected inspection" />
                        <span>{preview.image} <Badge value={preview.overall}/></span>
                    </div>}
                </div> : loading ? <Loading label="Loading inspections…" /> : <Empty title="No completed runs" icon="scan">Start an inspection from a registered dataset.</Empty>}
            </Panel>
            <Panel title="System health" icon="health">
                <div className="system-summary"><div className="system-indicator"><i className={`connection ${health ? 'online' : ''}`}/><div><strong>{health ? 'API online' : loading ? 'Connecting…' : 'API offline'}</strong>
                    <small>{health ? `FastAPI ${health.version} · ${health.worker_count} worker` : 'Local inspection service'}</small></div></div>
                    <Fields data={{ Storage: health?.storage, 'CUDA device': system ? (system.gpu.available ? system.gpu.name ?? 'Available' : 'Unavailable') : null,
                        'Vision engine': system ? (system.vision_loaded ? 'Loaded' : 'Idle') : null, 'Shadow classifier': system ? (system.shadow_model_exists ? 'Present' : 'Unavailable') : null }} />
                    <a className="button" href="#diagnostics">View diagnostics <Icon name="arrow" size={15}/></a>
                </div>
            </Panel>
            <Panel title="Recent activity" icon="history" action={<button className="text-button" onClick={onHistory}>View history <Icon name="arrow" size={15}/></button>}>
                {runs.length ? <div className="table-scroll"><table><thead><tr><th>Run</th><th>Profile</th><th>Status</th><th>Started</th><th><span className="sr-only">Open</span></th></tr></thead><tbody>
                    {runs.slice(0,5).map(run => <tr key={run.id}><td className="mono">{run.id.slice(0,8)}</td><td>{label(run.profile)}</td><td><Badge value={run.status}/></td>
                        <td className="muted">{dateTime(run.created_at)}</td><td><button className="icon-button quiet" aria-label={`Open run ${run.id.slice(0,8)}`} onClick={()=>onOpen(run)}><Icon name="arrow" size={16}/></button></td></tr>)}</tbody></table></div>
                    : <Empty title="Run activity will appear here" icon="history" />}
            </Panel>
            <Panel title="Profile timing" icon="chart" action={<button className="text-button" onClick={onResearch}>Research <Icon name="arrow" size={15}/></button>}>
                <div className="panel-body">{timeRows.length ? <><BarChart rows={timeRows} field="RuntimeSeconds" title="Reported runtime" unit="s" names={row=>String(row.Experiment)} />
                    <p className="fine-print">Historical CLI runs with different profile outputs. Timing is illustrative.</p></> : <Empty title="No timing records" icon="chart" />}</div>
            </Panel>
            <Panel title="Dataset inventory" icon="database" action={<span className="mono muted">{inventory.length} assemblies</span>}>
                {inventory.length ? <div className="table-scroll"><table><thead><tr><th>Assembly</th><th>Resolution</th><th>Photos</th><th>Expected IDs</th></tr></thead><tbody>
                    {inventory.map((item,index)=><tr key={item.assembly_id+index}><td>{item.assembly_id}</td><td className="mono">{item.width} × {item.height}</td><td>{item.images.length}</td><td>{item.components.length}</td></tr>)}</tbody></table></div>
                    : <Empty title="No dataset inventory"><a className="button" href="#datasets">Register a dataset</a></Empty>}
            </Panel>
        </div>
    </div>;
}

const experiments = [
    { id:'fusion', title:'Vision & fusion', group:'Development images', field:'CoveragePercent', unit:'%', context:'Single-run prediction coverage and elapsed time. Coverage is the fraction assigned a decisive result.' },
    { id:'ml', title:'Machine learning', group:'Synthetic holdout', field:'MeanMissingF1', unit:'', context:'Assembly-held-out synthetic comparison. Missing-part F1 balances precision and recall for removed components.' },
    { id:'agent', title:'Adaptive verification', group:'Development images', field:'RuntimeSeconds', unit:'s', context:'Historical CLI runs across different inspection profiles. Acquisition counts and coverage describe each workload.' },
    { id:'geometry', title:'Geometry coverage', group:'Development images', field:'ProvisionalMeasurements', unit:'', context:'Number of available image-space candidate measurements. Candidate identity and physical calibration are unverified.' },
    { id:'synthetic_geometry', title:'Geometry controls', group:'Synthetic perturbations', field:'candidate_count', unit:'', context:'Candidate counts on deliberately modified images. Error statistics use only cases with a predicted candidate.' },
    { id:'rl', title:'Policy research', group:'Synthetic holdout', field:'MeanMissingF1', unit:'', context:'Offline evidence-acquisition policies under a fixed cost model. These experiments are research records.' },
    { id:'real_review', title:'Reviewed subset', group:'Reviewed development images', field:'missing_f1', unit:'', context:'Metrics use the labelled subset. Unsure and hidden records are excluded from binary accuracy. Check labelled counts and missing truth in the table.' },
] as const;
const metricTitles: Record<string,string> = { CoveragePercent:'Decisive coverage', RuntimeSeconds:'Elapsed time', MeanMissingF1:'Missing-part F1', missing_f1:'Missing-part F1', ProvisionalMeasurements:'Provisional measurements', candidate_count:'Candidate measurements', MeanCoverage:'Mean coverage', coverage:'Decisive coverage', MeanFoldAccuracy:'Mean fold accuracy', MeanReward:'Mean reward', AgentCalls:'Tool attempts' };
const metricTitle = (name: string) => metricTitles[name] ?? label(name.replace(/([a-z])([A-Z])/g,'$1 $2'));
function rowName(row: Data) {
    return String(row.Experiment ?? row.profile ?? row.defect ?? [row.Configuration,row.Model ?? row.Policy].filter(Boolean).join(' / '));
}
function BarChart({ rows, field, title, unit, names = rowName }: { rows: Data[]; field: string; title: string; unit?: string; names?: (row: Data) => string }) {
    const values = rows.flatMap((row,index) => {const value=metricNumber(row[field]); return value === undefined ? [] : [{row,value,index}];});
    const min = Math.min(0,...values.map(item=>item.value));
    const max = Math.max(0,...values.map(item=>item.value));
    const span=max-min || 1;
    const origin=(0-min)/span*100;
    return values.length ? <figure className="bars"><figcaption>{title}{unit ? ` (${unit})` : ''}</figcaption>
        {values.map(({row,value,index})=><div className="bar-row" key={index}>
            <span title={names(row)}>{names(row)}</span><div className="bar-track" aria-hidden="true">
                <i className={value < 0 ? 'negative' : ''} style={{ left: Math.min(origin,(value-min)/span*100)+'%', width: Math.abs(value)/span*100+'%' }} />
                {min < 0 && <b style={{ left: origin+'%' }} />}</div>
            <strong className="mono">{Number.isInteger(value) ? value : value.toFixed(Math.abs(value) < 1 ? 3 : 2)}</strong>
        </div>)}</figure> : <Empty title="Metric is unavailable for this series" icon="chart"/>;
}

export function ResearchView({ benchmarks, error, onRetry }: { benchmarks: Benchmarks | null; error: string; onRetry: () => void }) {
    const [active,setActive] = useState<string>('fusion');
    const [chosen,setChosen] = useState('');
    const config = experiments.find(item=>item.id===active)!;
    const rows = benchmarks?.[active] ?? [];
    const columns = [...new Set(rows.flatMap(row=>Object.keys(row)))];
    const numeric = columns.filter(column=>rows.some(row=>metricNumber(row[column]) !== undefined));
    const field = numeric.includes(chosen) ? chosen : config.field;
    const unit = field.includes('Seconds') ? 's' : field.includes('Percent') || field==='MeanFoldAccuracy' ? '%' : '';
    return <div className="research-layout">
        <nav className="research-tabs" aria-label="Experiment collections">
            {experiments.map(item=><button key={item.id} type="button" aria-pressed={active===item.id} onClick={()=>{setActive(item.id);setChosen('');}}>
                <strong>{item.title}</strong><small>{item.group}</small><Icon name="chevron" size={15}/></button>)}
        </nav>
        <div className="research-body">
            <Panel title={config.title} icon="chart" action={numeric.length > 0 && <label className="inline-control">Metric<select value={field} onChange={e=>setChosen(e.target.value)}>
                {numeric.map(column=><option key={column} value={column}>{metricTitle(column)}</option>)}</select></label>}>
                <div className="panel-body"><div className="research-context"><span className="eyebrow">{config.group}</span><p>{config.context}</p></div>
                    {rows.length ? <BarChart rows={rows} field={field} title={metricTitle(field)} unit={unit}/> : error
                        ? <Message error>{error} <button className="text-button" onClick={onRetry}>Retry</button></Message>
                        : benchmarks ? <Empty title="Experiment artifacts unavailable" icon="chart" /> : <Loading label="Loading measured records…" />}
                </div>
            </Panel>
            {rows.length > 0 && <Panel title="Recorded measurements" action={<span className="mono muted">{rows.length} rows</span>}>
                <div className="table-scroll research-table"><table><thead><tr>{columns.map(column=><th key={column}>{metricTitle(column)}</th>)}</tr></thead><tbody>
                    {rows.map((row,index)=><tr key={index}>{columns.map(column=><td key={column} className={numeric.includes(column)?'mono':''}>
                        {typeof row[column]==='string' && numeric.includes(column) && metricNumber(row[column]) !== undefined ? Number(row[column]).toLocaleString(undefined,{maximumFractionDigits:4}) : display(row[column] ?? '—')}
                    </td>)}</tr>)}</tbody></table></div>
            </Panel>}
        </div>
    </div>;
}

function Measure({ title, value, unit, limit }: { title: string; value: unknown; unit: string; limit?: unknown }) {
    return <div className="measure"><span>{title}</span><strong className="mono">{fmt(value)} <small>{unit}</small></strong>
        {typeof limit === 'number' && <small>Screen limit {fmt(limit)} {unit}</small>}</div>;
}

export function GeometryView({ record, artifacts, path, component, onSelect, onStudio }: {
    record: ImageRecord; artifacts: string[]; path: string; component: number | null; onSelect: (id: number) => void; onStudio: () => void;
}) {
    const [onlyMeasured,setOnlyMeasured] = useState(true);
    const all = record.geometry ?? [];
    const measured = all.filter(item=>item.geometry_state==='PROVISIONAL');
    const rows = onlyMeasured ? measured : all;
    const selected = rows.find(item=>item.stencil_id===component) ?? rows[0];
    const imageAsset = selected ? `geometry/${selected.stencil_id}_geometry.png` : '';
    const range = selected?.displacement_screen_range_px;
    return <>
        <Message>Provisional 2D geometry. Displacement is measured in image pixels, and size values are relative ratios. Physical dimensions require calibration.</Message>
        {!record.geometry ? <Empty title="Geometry was not requested" icon="geometry">Run with provisional geometry enabled to produce screening records.</Empty> :
        <div className="geometry-layout">
            <Panel title="Expected vs. observed" icon="geometry" action={selected && <button className="text-button" onClick={()=>{onSelect(selected.stencil_id);onStudio();}}>Open in studio <Icon name="arrow" size={15}/></button>}>
                <div className="geometry-preview">
                    {selected && artifacts.includes(imageAsset) ?
                        // eslint-disable-next-line @next/next/no-img-element
                        <img src={artifactUrl(path,imageAsset)} alt={`Expected outline, candidate outline and displacement for ${selected.name}`} />
                        : <Empty title="No geometric overlay" icon="geometry">Select a component with a measured candidate.</Empty>}
                </div>
                {selected && <><div className="geometry-key"><span className="key-expected">Expected outline</span><span className="key-observed">Candidate outline</span><span className="key-vector">Centroid displacement</span></div>
                    <div className="measure-grid"><Measure title="Displacement" value={selected.displacement_px} unit="px" limit={selected.position_screen_px} />
                        <Measure title="Diameter ratio" value={selected.equivalent_diameter_ratio} unit="×" />
                        <Measure title="Contour overlap" value={selected.iou} unit="IoU" />
                        <Measure title="Orientation delta" value={selected.orientation_delta_deg} unit="°" /></div>
                    <div className="panel-body"><div className="geometry-summary"><strong>{selected.name}</strong>{selected.position_flag && <Badge value={selected.position_flag}/>}{selected.size_flag && <Badge value={selected.size_flag}/>}</div>
                        {Array.isArray(range) && <p className="muted">Heuristic displacement range <strong className="mono">{fmt(range[0])}–{fmt(range[1])} px</strong></p>}
                        <p className="muted">{String(selected.reason ?? '')}</p>
                        <details><summary>Measurement evidence</summary><Fields data={selected}/></details>
                    </div></>}
            </Panel>
            <Panel title="Screening records" icon="layers" action={<span className="mono muted">{measured.length} / {all.length}</span>}>
                <div className="filter-bar"><label className="checkbox"><input type="checkbox" checked={onlyMeasured} onChange={e=>setOnlyMeasured(e.target.checked)}/>Measured only</label></div>
                {rows.length ? <div className="table-scroll geometry-table"><table><thead><tr><th>Component</th><th>Distance</th><th>Position</th></tr></thead><tbody>
                    {rows.map((item: Geometry)=><tr key={item.stencil_id} className={item.stencil_id===selected?.stencil_id ? 'selected-row' : ''}><td><button className="text-button" aria-pressed={item.stencil_id===selected?.stencil_id} onClick={()=>onSelect(item.stencil_id)}>{item.name}</button><small>#{item.stencil_id}</small></td>
                        <td className="mono">{fmt(item.displacement_px)}</td><td><Badge value={item.position_flag ?? item.geometry_state}/></td></tr>)}</tbody></table></div>
                    : <Empty title="No provisional candidates" icon="geometry">Turn off the filter to see withheld records.</Empty>}
            </Panel>
        </div>}
    </>;
}

export function AgentView({ trace, components, onComponent }: { trace: AgentTrace | null; components: Component[]; onComponent: (id: number) => void }) {
    const [active,setActive]=useState<number | null>(null);
    const [toolFilter,setToolFilter]=useState('');
    if (!trace) return <Empty title="No agent execution trace" icon="agent">Choose an adaptive inspection with a recorded trace.</Empty>;
    const tools = Object.keys(trace.tool_counts ?? {});
    const events = trace.trace.filter(event=>!toolFilter || event.tool===toolFilter);
    const selected = events.find(event=>event.step===active) ?? events[0];
    const nodes = [...new Set((trace.transitions ?? []).map(item=>item.phase))];
    const toolTime = trace.trace.reduce((sum,item)=>sum+item.elapsed_seconds,0);
    const verify = trace.transitions?.find(item=>item.phase==='verify' && item.after_step===selected?.step);
    const decision = trace.transitions?.find(item=>item.phase==='plan' && item.after_step===((selected?.step ?? 1)-1));
    return <>
        <div className="agent-kpis">
            <div className="measure"><span>Budget used</span><strong className="mono">{trace.used} / {trace.budget}</strong></div>
            <div className="measure"><span>Remaining attempts</span><strong className="mono">{Math.max(0,trace.budget-trace.used)}</strong></div>
            <Measure title="Tool time" value={toolTime} unit="s" />
            <div className="measure"><span>Termination</span><strong>{label(trace.stop_reason)}</strong><small>{label(trace.runtime)} runtime</small></div>
        </div>
        <Panel title="Recorded workflow" icon="agent" action={<Badge value={label(trace.runtime)}/>}>
            <div className="panel-body">
                {nodes.length ? <div className="workflow-nodes">{nodes.map((node,index)=><div key={node}><button type="button" aria-pressed={selected !== undefined && (node==='verify' && !!verify || node==='plan' && !!decision)}
                    disabled={!['verify','plan'].includes(node)} onClick={()=>document.getElementById(node==='plan' ? 'agent-plan' : 'agent-verify')?.focus()}>
                    <Icon name={node==='verify' || node==='finish' ? 'check' : 'agent'} size={17}/><strong>{label(node)}</strong>
                    <small>{trace.transitions?.filter(item=>item.phase===node).length} recorded</small>
                </button>{index<nodes.length-1 && <Icon name="arrow" size={17}/>}</div>)}</div>
                : <p className="muted">This saved run includes tool attempts. Explicit state transitions are available in newer adaptive runs.</p>}
                {trace.unavailable_tools && Object.keys(trace.unavailable_tools).length > 0 && <Message>{Object.entries(trace.unavailable_tools).map(([tool,reason])=>`${label(tool)}: ${reason}`).join(' · ')}</Message>}
            </div>
        </Panel>
        <div className="agent-layout">
            <Panel title="Execution timeline" icon="clock" action={<select aria-label="Filter tool attempts" value={toolFilter} onChange={e=>{setToolFilter(e.target.value);setActive(null);}}>
                <option value="">All tools</option>{tools.map(tool=><option value={tool} key={tool}>{label(tool)}</option>)}</select>}>
                {events.length ? <div className="table-scroll timeline"><table><thead><tr><th>Step</th><th>Operation</th><th>Outcome</th><th>Time</th><th>Remaining</th></tr></thead><tbody>
                    {events.map(event=><tr key={event.step} className={selected?.step===event.step?'selected-row':''}><td className="mono">{String(event.step).padStart(2,'0')}</td>
                        <td><button className="text-button" aria-pressed={selected?.step===event.step} onClick={()=>setActive(event.step)}>{label(event.tool)} · #{event.stencil_id}</button></td>
                        <td><Badge value={event.outcome}/></td><td className="mono">{fmt(event.elapsed_seconds,3)} s</td><td className="mono">{event.remaining_budget ?? Math.max(0,trace.budget-event.step)}</td></tr>)}
                </tbody></table></div> : <Empty title="No recorded attempts" icon="clock">The selected trace has no tool executions in this view.</Empty>}
            </Panel>
            <Panel title="Verification evidence" icon="layers">
                {selected ? <div className="panel-body">
                    <div className="geometry-summary"><strong>{label(selected.tool)} · #{selected.stencil_id}</strong><Badge value={selected.outcome}/></div>
                    <h3 tabIndex={-1} id="agent-plan">Selection reason</h3><p>{selected.reason}</p>
                    <h3 tabIndex={-1} id="agent-verify">Verification</h3>
                    {verify ? <><Badge value={verify.verification ?? String(verify.outcome ?? 'Recorded')} /><Fields data={verify.detail}/></> : <p className="muted">No separate verification event was recorded.</p>}
                    <button className="button" onClick={()=>onComponent(selected.stencil_id)}>Inspect component <Icon name="arrow" size={15}/></button>
                </div> : <Empty title="Select an execution" icon="agent" />}
            </Panel>
        </div>
        <Panel title="Review queue" icon="scan" action={<span className="mono muted">{trace.review_ids.length}</span>}>
            <div className="panel-body chip-list">{trace.review_ids.length ? trace.review_ids.map(id=><button key={id} className="button compact" onClick={()=>onComponent(id)}>
                <span className="mono">#{id}</span>{components.find(item=>item.stencil_id===id)?.name ?? 'Component'}</button>) : <p className="muted">No review IDs were recorded.</p>}</div>
        </Panel>
    </>;
}
