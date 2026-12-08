'use client';

import { useEffect, useRef, useState } from 'react';
import type { FormEvent, PointerEvent } from 'react';
import { api, artifactUrl, expectedBox, filterComponents, post } from '../lib/api';
import type { Component, ComponentDetail, Data, ImageRecord, Review } from '../lib/api';
import { dateTime, hitRegion, label, states } from '../lib/workstation';
import { Badge, Empty, Fields, Icon, Loading, Message, Panel } from './ui';

type Position = { zoom: number; x: number; y: number };
const fitted: Position = { zoom: 1, x: 0, y: 0 };
const constrainZoom = (value: number) => Math.min(6, Math.max(1, value));

async function download(url: string, filename: string) {
    const response = await fetch(url);
    if (!response.ok) throw new Error('Image export failed (HTTP ' + response.status + ').');
    const file = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = file;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(file), 1500);
}

function Viewer({ title, frame, original, overlay, comparison, wipe, opacity, position, setPosition, record, candidates, selection, onSelect }: {
    title: string; frame: 'cad' | 'real'; original: string; overlay?: string; comparison?: string; wipe: number; opacity: number;
    position: Position; setPosition: (position: Position) => void; record: ImageRecord; candidates: Component[];
    selection?: Component; onSelect: (id: number) => void;
}) {
    const [size, setSize] = useState({ width: 0, height: 0 });
    const [loadError, setLoadError] = useState('');
    const [controlError, setControlError] = useState('');
    const [expanded, setExpanded] = useState(false);
    const root = useRef<HTMLDivElement>(null);
    const surface = useRef<HTMLDivElement>(null);
    const image = useRef<HTMLImageElement>(null);
    const drag = useRef<{ id: number; x: number; y: number; start: Position } | null>(null);
    const box = expectedBox(selection, record.report.alignment, frame);
    const originalLabel = frame === 'cad' ? 'CAD reference' : 'Physical image';

    async function toggleFullscreen() {
        const node = root.current;
        if (!node) return;
        if (expanded) { setExpanded(false); return; }
        if (document.fullscreenElement === node) { await document.exitFullscreen(); return; }
        try {
            if (!node.requestFullscreen) { setExpanded(true); return; }
            await node.requestFullscreen();
        } catch {
            setExpanded(true);
        }
    }

    useEffect(() => {
        if (!expanded) return;
        const previousOverflow = document.body.style.overflow;
        document.body.style.overflow = 'hidden';
        function exit(event: KeyboardEvent) {
            if (event.key === 'Escape') setExpanded(false);
        }
        document.addEventListener('keydown', exit);
        return () => {
            document.body.style.overflow = previousOverflow;
            document.removeEventListener('keydown', exit);
        };
    }, [expanded]);

    function end(event: PointerEvent<HTMLDivElement>) {
        const previous = drag.current;
        if (!previous || event.pointerId !== previous.id) return;
        drag.current = null;
        if (Math.hypot(event.clientX - previous.x, event.clientY - previous.y) > 4) return;
        const bounds = image.current?.getBoundingClientRect();
        if (!bounds || !size.width) return;
        const x = (event.clientX - bounds.left) * size.width / bounds.width;
        const y = (event.clientY - bounds.top) * size.height / bounds.height;
        const selection = hitRegion(candidates, record.report.alignment, frame, x, y);
        if (selection) onSelect(selection.stencil_id);
    }

    useEffect(() => {
        const node = surface.current;
        if (!node) return;
        function wheel(event: WheelEvent) {
            if (!event.ctrlKey && !event.metaKey && document.activeElement !== node) return;
            event.preventDefault();
            if (!node) return;
            const bounds = node.getBoundingClientRect();
            const zoom = constrainZoom(position.zoom * Math.exp(-event.deltaY * .002));
            if (zoom === 1) { setPosition(fitted); return; }
            const scale = zoom / position.zoom;
            const x = (event.clientX - bounds.left) / bounds.width - .5;
            const y = (event.clientY - bounds.top) / bounds.height - .5;
            setPosition({ zoom, x: x + (position.x - x) * scale, y: y + (position.y - y) * scale });
        }
        node.addEventListener('wheel', wheel, { passive: false });
        return () => node.removeEventListener('wheel', wheel);
    }, [position, setPosition]);

    return <div className={expanded ? 'viewer viewer-expanded' : 'viewer'} ref={root}>
        <div className="viewer-header"><strong><Icon name={frame === 'cad' ? 'box' : 'scan'} size={16} />{title}</strong>
            <div className="viewer-actions">
                <a className="icon-button quiet" title={`Open ${originalLabel} original`} aria-label={`Open ${originalLabel} original`} href={original} target="_blank" rel="noreferrer"><Icon name="external" size={15} /></a>
                <button className="icon-button quiet" disabled={!overlay} title={`Export ${originalLabel} annotation`} aria-label={`Export ${originalLabel} annotation`}
                    onClick={() => { if (overlay) void download(overlay, frame + '_inspection.png').catch(e => setControlError(String(e))); }}><Icon name="download" size={16} /></button>
                <button className="icon-button quiet" title={`Fullscreen ${title}`} aria-label={`Fullscreen ${title}`}
                    onClick={() => void toggleFullscreen().catch(error => setControlError(String(error)))}><Icon name="expand" size={16} /></button>
            </div>
        </div>
        {(loadError || controlError) && <Message error>{loadError || controlError}</Message>}
        <div ref={surface} className="view-surface" role="region" aria-label={title + ' viewport'} tabIndex={0}
            onPointerDown={event => {
                if (event.button !== 0) return;
                event.currentTarget.setPointerCapture(event.pointerId);
                drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, start: position };
            }}
            onPointerMove={event => {
                const start = drag.current;
                if (!start || start.id !== event.pointerId || Math.hypot(event.clientX - start.x, event.clientY - start.y) <= 4) return;
                const bounds = event.currentTarget.getBoundingClientRect();
                setPosition({ ...start.start, x: start.start.x + (event.clientX - start.x) / bounds.width,
                    y: start.start.y + (event.clientY - start.y) / bounds.height });
            }}
            onPointerUp={end} onPointerCancel={() => drag.current = null}
            onKeyDown={event => {
                const deltas: Record<string, [number, number]> = { ArrowUp:[0,-.06], ArrowDown:[0,.06], ArrowLeft:[-.06,0], ArrowRight:[.06,0] };
                if (event.key in deltas) {
                    event.preventDefault();
                    const [dx,dy] = deltas[event.key];
                    setPosition({ ...position, x: position.x + dx, y: position.y + dy });
                } else if (event.key === '+' || event.key === '=' || event.key === '-') {
                    event.preventDefault();
                    setPosition({ ...position, zoom: constrainZoom(position.zoom + (event.key === '-' ? -.25 : .25)) });
                } else if (event.key === '0' || event.key === 'Home') {
                    event.preventDefault();
                    setPosition(fitted);
                }
            }}>
            {!size.width && !loadError && <Loading label="Loading image…" />}
            <div className="view-plane" style={{
                width: size.width ? `min(100%, calc(var(--viewer-height) * ${size.width / size.height}))` : '1px',
                aspectRatio: size.width ? size.width / size.height : 1,
                transform: `translate(${position.x * 100}%, ${position.y * 100}%) scale(${position.zoom})`,
            }}>
                {/* Local API assets retain their original pixels and aspect ratio. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img ref={image} alt={originalLabel} src={original} draggable={false} onLoad={event => {
                    setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight }); setLoadError('');
                }} onError={() => setLoadError('Original image unavailable.')} />
                {overlay && opacity > 0 && !comparison &&
                    // eslint-disable-next-line @next/next/no-img-element
                    <img className="view-overlay" alt="" src={overlay} draggable={false} style={{ opacity }} onError={() => setLoadError('Annotation image unavailable.')} />}
                {comparison &&
                    // eslint-disable-next-line @next/next/no-img-element
                    <img className="view-overlay" alt="Physical comparison layer" draggable={false} src={comparison} style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} />}
                {comparison && <span className="wipe-line" style={{ left: wipe + '%' }} />}
                {box && size.width > 0 && selection && <svg className="region-mark" role="img" aria-label={`Expected location of component ${selection.stencil_id}`} viewBox={`0 0 ${size.width} ${size.height}`}>
                    <rect x={box[0]} y={box[1]} width={box[2]} height={box[3]} fill="none" stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" strokeDasharray="6 3" />
                </svg>}
            </div>
        </div>
        <div className="viewer-footer"><span>{comparison ? 'CAD left · Physical right' : frame === 'cad' ? 'Expected component regions' : 'Projected expected locations'}</span>
            <span className="mono">{size.width ? `${size.width} × ${size.height}` : '—'}</span></div>
    </div>;
}

const cropNames: Record<string, string> = { 'cad_crop.png':'Expected CAD', 'real_crop.png':'Physical crop', 'expected_mask.png':'Expected mask',
    'candidate_mask.png':'Observed candidate', 'feature_distance.png':'Feature distance' };

function Evidence({ component, path, artifacts, record }: { component: Component; path: string; artifacts: string[]; record: ImageRecord }) {
    const [tab, setTab] = useState('Evidence');
    const [detail, setDetail] = useState<ComponentDetail>();
    const [detailError, setDetailError] = useState('');
    const [reload, setReload] = useState(0);
    const [reviewer, setReviewer] = useState('');
    const [decision, setDecision] = useState('UNCERTAIN');
    const [note, setNote] = useState('');
    const [posting, setPosting] = useState(false);
    const endpoint = `${path}/components/${component.stencil_id}`;
    useEffect(() => {
        const controller = new AbortController();
        api<ComponentDetail>(endpoint, { signal: controller.signal }).then(setDetail).catch(e => {
            if (!controller.signal.aborted) setDetailError(String(e));
        });
        return () => controller.abort();
    }, [endpoint, reload]);
    const candidates = artifacts.filter(artifact => artifact.startsWith('vision/'+component.stencil_id+'/'));
    const geometryArtifact = `geometry/${component.stencil_id}_geometry.png`;
    const geometry = detail?.geometry ?? record.geometry?.find(item => item.stencil_id === component.stencil_id);
    const current = detail?.component ?? component;
    async function saveReview(event: FormEvent) {
        event.preventDefault();
        if (posting || !note.trim() || !reviewer.trim()) return;
        setPosting(true);
        setDetailError('');
        try {
            const review = await post<Review>(endpoint + '/reviews', { reviewer: reviewer.trim(), decision, note: note.trim() });
            setDetail(previous => previous ? { ...previous, reviews: [...previous.reviews, review] } : previous);
            setNote('');
            setReload(value => value + 1);
        } catch (error) { setDetailError(String(error)); }
        finally { setPosting(false); }
    }
    return <div className="evidence">
        <div className="evidence-head"><div><small className="mono">STENCIL {String(component.stencil_id).padStart(3,'0')}</small><h3>{component.name}</h3></div><Badge value={component.status} /></div>
        <div className="segments" aria-label="Component evidence sections">{['Evidence','Candidates','Review'].map(name => <button key={name}
            type="button" aria-pressed={tab === name} onClick={() => setTab(name)}>{name}</button>)}</div>
        {detailError && <Message error>{detailError} <button className="text-button" onClick={() => {setDetailError('');setReload(x=>x+1);}}>Retry</button></Message>}
        {tab === 'Evidence' && <div className="evidence-body"><p className="reason">{current.reason}</p>
            <Fields data={{ visibility: label(component.visibility), category: current.evidence?.category, presence: label(component.presence), geometry: geometry ? label(geometry.geometry_state) : 'Unavailable' }} />
            {[['Classical evidence', current.evidence], ['Neural evidence', current.vision], ['Fusion', current.fusion], ['Agent verification', current.agent]].map(([name,data]) =>
                <details key={String(name)}><summary>{String(name)}</summary><Fields data={data as Data | undefined} /></details>)}
        </div>}
        {tab === 'Candidates' && <div className="evidence-body">
            {candidates.length || artifacts.includes(geometryArtifact) ? <div className="crop-grid">
                {[...candidates, ...(artifacts.includes(geometryArtifact) ? [geometryArtifact] : [])].map(item => {
                    const name = cropNames[item.split('/').at(-1) ?? ''] ?? 'Geometry overlay';
                    return <a key={item} href={artifactUrl(path,item)} target="_blank" rel="noreferrer">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={artifactUrl(path,item)} alt={name} loading="lazy" /><span>{name}</span></a>;
                })}</div> : <Empty title="No candidate artifacts">This inspection did not save a crop or segmentation for this component.</Empty>}
            {Boolean(current.vision?.sam) && <details><summary>Segmentation evidence</summary><Fields data={current.vision?.sam as Data} /></details>}
            <small className="muted">Candidate masks describe possible observed geometry. Identity is unverified.</small>
        </div>}
        {tab === 'Review' && <div className="evidence-body">
            <p className="muted">Review decisions are stored separately from the machine result.</p>
            {!detail && !detailError ? <Loading label="Loading saved reviews…" /> : <form className="field-stack" onSubmit={saveReview}>
                <label>Reviewer<input required maxLength={100} value={reviewer} onChange={e => setReviewer(e.target.value)} /></label>
                <label>Review decision<select value={decision} onChange={e => setDecision(e.target.value)}>
                    {['PRESENT','MISSING','UNCERTAIN','NOT_ASSESSABLE'].map(item => <option key={item} value={item}>{label(item)}</option>)}</select></label>
                <label>Evidence note<textarea required maxLength={2000} value={note} onChange={e => setNote(e.target.value)} rows={3} /></label>
                <button className="button primary" disabled={!detail || posting || !note.trim() || !reviewer.trim()}>{posting ? 'Saving…' : 'Record review'}</button>
            </form>}
            {detail?.reviews.map(review => <article className="review" key={review.id}><Badge value={review.decision}/><p>{review.note}</p><small>{review.reviewer} · {dateTime(review.created_at)}</small></article>)}
        </div>}
    </div>;
}

export default function Studio({ record, path, artifacts, selectedId, onSelect }: {
    record: ImageRecord; path: string; artifacts: string[]; selectedId: number | null; onSelect: (id: number | null) => void;
}) {
    const [position, setPosition] = useState(fitted);
    const [annotations, setAnnotations] = useState(true);
    const [opacity, setOpacity] = useState(.88);
    const [search, setSearch] = useState('');
    const [filter, setFilter] = useState('ALL');
    const [sort, setSort] = useState('id');
    const [mode, setMode] = useState<'pair'|'wipe'>('pair');
    const [wipe, setWipe] = useState(50);
    const rows = record.report.components;
    const selected = rows.find(row => row.stencil_id === selectedId);
    const filtered = filterComponents(rows, search, filter).sort((a,b) => sort === 'name' ? a.name.localeCompare(b.name) :
        sort === 'status' ? a.status.localeCompare(b.status) || a.stencil_id - b.stencil_id : a.stencil_id - b.stencil_id);
    const hasWipe = record.report.alignment.method === 'identity' && record.report.alignment.accepted === true
        && artifacts.includes('cad_original.png') && artifacts.includes('real_original.png');
    const useWipe = mode === 'wipe' && hasWipe;
    const zoom = (amount: number) => setPosition(previous => ({ ...previous, zoom: constrainZoom(previous.zoom + amount) }));
    const camera = (frame: 'cad' | 'real', title: string) => {
        const original = frame+'_original.png';
        const annotated = frame+'_inspection.png';
        return artifacts.includes(original) ? <Viewer key={frame} title={title} frame={frame} original={artifactUrl(path,original)}
            overlay={artifacts.includes(annotated) ? artifactUrl(path,annotated) : undefined} opacity={annotations ? opacity : 0}
            comparison={useWipe ? artifactUrl(path,'real_original.png') : undefined} wipe={wipe}
            position={position} setPosition={setPosition} record={record} candidates={filtered} selection={selected} onSelect={onSelect} />
            : <Empty key={frame} title={title + ' unavailable'} icon="scan">The run did not provide this original image.</Empty>;
    };
    return <>
        <div className="studio-status"><div><Icon name="scan" size={16} /><strong>{record.report.image}</strong><Badge value={record.report.overall}/></div>
            <div>{states.map(state => <button key={state} type="button" aria-pressed={filter === state} onClick={() => setFilter(filter === state ? 'ALL' : state)}
                data-tone={state.toLowerCase()}><i /><span>{label(state)}</span><b>{record.report.counts[state] ?? 0}</b></button>)}</div></div>
        <div className="studio-layout">
        <section className="panel studio-canvas" aria-label="Linked inspection viewers">
            <div className="studio-tools">
                <div className="segments"><button type="button" aria-pressed={!useWipe} onClick={() => setMode('pair')}>Side by side</button>
                    <button type="button" disabled={!hasWipe} title={hasWipe ? 'Compare images in their shared frame' : 'Comparison wipe requires identity registration'} aria-pressed={useWipe}
                        onClick={() => setMode('wipe')}>Comparison wipe</button></div>
                <div className="zoom-tools">
                    <button className="icon-button" title="Zoom out" aria-label="Zoom out" onClick={() => zoom(-.25)}><Icon name="minus" size={15}/></button>
                    <output aria-label="Linked zoom" className="mono">{Math.round(position.zoom * 100)}%</output>
                    <button className="icon-button" title="Zoom in" aria-label="Zoom in" onClick={() => zoom(.25)}><Icon name="plus" size={15}/></button>
                    <button className="button compact" onClick={() => setPosition(fitted)}><Icon name="fit" size={15}/>Fit</button>
                    <button className="icon-button quiet" title="Reset linked view" aria-label="Reset linked view" onClick={() => {setPosition(fitted);setAnnotations(true);setOpacity(.88);setWipe(50);}}><Icon name="reset" size={15}/></button>
                </div>
                <div className="layer-tools">{useWipe ? <label>Wipe <input aria-label="Comparison wipe position" type="range" value={wipe} onChange={e => setWipe(Number(e.target.value))} /></label> :
                    <><label className="checkbox"><input type="checkbox" checked={annotations} onChange={e => setAnnotations(e.target.checked)} /><Icon name="layers" size={15} />Annotations</label>
                    <label className="slider-label"><span>Opacity</span><input aria-label="Annotation opacity" type="range" min="0" max="1" step=".05" disabled={!annotations} value={opacity} onChange={e => setOpacity(Number(e.target.value))} /></label></>}</div>
            </div>
            {record.report.alignment.accepted === false && <Message error>Registration failed. Physical projected locations are unavailable. {String(record.report.alignment.reason ?? '')}</Message>}
            <div className={useWipe ? 'viewer-grid comparison' : 'viewer-grid'}>
                {camera('cad',useWipe ? 'Registered comparison' : 'CAD reference')}{!useWipe && camera('real','Physical image')}
            </div>
            <p className="canvas-note">Projected regions mark expected locations. Candidate masks are available in the evidence inspector.</p>
        </section>
        <div className="studio-lower">
            <Panel title="Component inventory" icon="database" action={<span className="muted mono">{filtered.length} / {rows.length}</span>}>
                <div className="filter-bar"><label className="search-input"><Icon name="search" size={17} /><input aria-label="Search components" placeholder="Search component or stencil…" value={search} onChange={e => setSearch(e.target.value)} /></label>
                    <select aria-label="Filter status" value={filter} onChange={e => setFilter(e.target.value)}><option value="ALL">All statuses</option>
                        {states.map(state => <option key={state} value={state}>{label(state)}</option>)}</select>
                    <select aria-label="Sort components" value={sort} onChange={e => setSort(e.target.value)}><option value="id">Sort by stencil</option><option value="name">Sort by name</option><option value="status">Sort by status</option></select></div>
                {filtered.length ? <div className="table-scroll inventory-table"><table><thead><tr><th>Stencil</th><th>Component</th><th>Visibility</th><th>Decision</th></tr></thead><tbody>
                    {filtered.map(row => <tr key={row.stencil_id} className={row.stencil_id === selectedId ? 'selected-row' : undefined}>
                        <td className="mono">{String(row.stencil_id).padStart(3,'0')}</td>
                        <td><button className="text-button" aria-pressed={row.stencil_id === selectedId} onClick={() => onSelect(row.stencil_id)}>{row.name}</button></td>
                        <td className="muted">{label(row.visibility)}</td><td><Badge value={row.status} /></td>
                    </tr>)}</tbody></table></div> : <Empty title="No matching components">Adjust the search or status filter.</Empty>}
            </Panel>
            <Panel title="Evidence inspector" icon="layers">
                {selected ? <Evidence key={path+selected.stencil_id} component={selected} path={path} artifacts={artifacts} record={record} /> :
                    <Empty title="Select a component" icon="scan">Choose a projected region in either viewer or select a component from the inventory.</Empty>}
            </Panel>
        </div>
        </div>
    </>;
}
