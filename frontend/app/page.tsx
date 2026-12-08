'use client';
import { useCallback, useEffect, useState } from 'react';
import { api, BASE, imagePath } from '../lib/api';
import type { Benchmarks, Dataset, Health, ImageRecord, Run, RuntimeInfo } from '../lib/api';
import { Badge, Empty, Icon, Loading, Message, RunProgress } from './ui';
import type { IconName } from './ui';
import Studio from './studio';
import { AgentView, GeometryView, Overview, ResearchView } from './analysis-views';
import { DatasetsView, DiagnosticsView, HistoryView } from './operations';
import Copilot from './copilot';

const navigation = [
    { name: 'Inspection', items: [['overview','Overview','overview'],['studio','Inspection Studio','scan'],['geometry','Geometry','geometry']] },
    { name: 'Intelligence', items: [['agent','Agent observability','agent'],['research','Research','chart'],['copilot','Copilot','chat']] },
    { name: 'Operations', items: [['datasets','Datasets','database'],['history','Run history','history'],['diagnostics','Diagnostics','health']] },
] as const;
type Page = typeof navigation[number]['items'][number][0];
const pages = navigation.flatMap(group => [...group.items]);
const descriptions: Record<Page, string> = {
    overview: 'Inspection activity, evidence coverage and workstation health.',
    studio: 'Compare registered CAD and physical evidence.',
    geometry: 'Image-space measurements and geometric screening.',
    agent: 'Inspect recorded verification decisions and tool executions.',
    research: 'Measured experiments and reviewed inspection outcomes.',
    copilot: 'Ask questions about inspection records and documented methods.',
    datasets: 'Register a dataset and configure an inspection run.',
    history: 'Find, compare and reopen recorded inspections.',
    diagnostics: 'API connectivity, hardware and model availability.',
};

export default function Workstation() {
    const [page, setPage] = useState<Page>('overview');
    const [navOpen, setNavOpen] = useState(false);
    const [health, setHealth] = useState<Health | null>(null);
    const [system, setSystem] = useState<RuntimeInfo | null>(null);
    const [benchmarks, setBenchmarks] = useState<Benchmarks | null>(null);
    const [runs, setRuns] = useState<Run[]>([]);
    const [datasets, setDatasets] = useState<Dataset[]>([]);
    const [runId, setRunId] = useState('');
    const [imageId, setImageId] = useState('');
    const [component, setComponent] = useState<number | null>(null);
    const [catalogError, setCatalogError] = useState('');
    const [catalogLoading, setCatalogLoading] = useState(true);
    const [supplementalError, setSupplementalError] = useState('');
    const [imageState, setImageState] = useState<{ path: string; report?: ImageRecord; artifacts: string[]; error?: string; artifactError?: string }>();
    const [imageRevision, setImageRevision] = useState(0);

    const refresh = useCallback(async (signal?: AbortSignal) => {
        const results = await Promise.allSettled([api<Health>('/api/health', { signal }), api<Run[]>('/api/runs', { signal }), api<Dataset[]>('/api/datasets', { signal })]);
        if (signal?.aborted) return;
        const [status, saved, inventory] = results;
        setHealth(status.status === 'fulfilled' ? status.value : null);
        if (saved.status === 'fulfilled') {
            const nextRuns = saved.value;
            setRuns(nextRuns);
            setRunId(id => nextRuns.some(run => run.id === id) ? id : nextRuns.find(run => run.status === 'completed')?.id ?? nextRuns[0]?.id ?? '');
        }
        if (inventory.status === 'fulfilled') setDatasets(inventory.value);
        setCatalogLoading(false);
        setCatalogError(results.some(item => item.status === 'rejected') ? 'The local API could not return the full catalog. Check that the backend is running.' : '');
    }, []);

    const refreshSupplemental = useCallback(async (signal?: AbortSignal) => {
        const [runtime, research] = await Promise.allSettled([api<RuntimeInfo>('/api/system',{signal}), api<Benchmarks>('/api/benchmarks',{signal})]);
        if (signal?.aborted) return;
        if (runtime.status === 'fulfilled') setSystem(runtime.value);
        if (research.status === 'fulfilled') setBenchmarks(research.value);
        setSupplementalError(runtime.status === 'rejected' || research.status === 'rejected' ? 'Some workstation diagnostics or research records could not be loaded.' : '');
    }, []);

    useEffect(() => {
        function currentPage() {
            const hash = window.location.hash.slice(1);
            const target = pages.find(item => item[0] === hash);
            setPage(target?.[0] ?? 'overview');
            setNavOpen(false);
        }
        currentPage();
        window.addEventListener('hashchange', currentPage);
        const controller = new AbortController();
        void refresh(controller.signal);
        void refreshSupplemental(controller.signal);
        const timer = window.setInterval(() => void refresh(controller.signal), 4500);
        return () => {
            window.removeEventListener('hashchange', currentPage);
            window.clearInterval(timer);
            controller.abort();
        };
    }, [refresh, refreshSupplemental]);

    const run = runs.find(item => item.id === runId);
    const imageSummary = run?.summary?.find(item => item.image_id === imageId) ?? run?.summary?.[0];
    const path = run?.status === 'completed' && imageSummary ? imagePath(run.id, imageSummary.image_id) : '';
    const image = imageState?.path === path && imageState.report ? imageState.report : null;
    const artifacts = imageState?.path === path ? imageState.artifacts : [];
    useEffect(() => {
        if (!path) return;
        const controller = new AbortController();
        Promise.allSettled([api<ImageRecord>(path,{signal:controller.signal}), api<string[]>(path+'/artifacts',{signal:controller.signal})]).then(([record, assets]) => {
            if (controller.signal.aborted) return;
            setImageState({ path, artifacts: assets.status === 'fulfilled' ? assets.value : [],
                report: record.status === 'fulfilled' ? record.value : undefined,
                error: record.status === 'rejected' ? String(record.reason) : undefined,
                artifactError: assets.status === 'rejected' ? 'Image artifacts could not be loaded. Refresh to retry.' : undefined });
        });
        return () => controller.abort();
    }, [path, imageRevision]);

    function navigate(target: Page) {
        setPage(target);
        setNavOpen(false);
        window.location.hash = target;
        window.scrollTo({ top: 0, behavior: 'instant' });
    }
    function chooseRun(id: string) {
        setRunId(id);
        setImageId('');
        setComponent(null);
    }
    function openRun(item: Run) {
        setRuns(current => current.some(saved => saved.id === item.id) ? current : [item, ...current]);
        chooseRun(item.id);
        navigate('studio');
    }
    const active = pages.find(item => item[0] === page)!;
    const title = page === 'overview' ? 'Inspection overview' : page === 'geometry' ? 'Geometry & metrology' : page === 'research' ? 'Research & experiments' : page === 'copilot' ? 'Inspection Copilot' : active[1];
    const scope = ['studio','geometry','agent'].includes(page);
    const refreshAll = () => { void refresh(); void refreshSupplemental(); setImageRevision(value => value + 1); };

    return <div className="shell">
        <a className="skip" href="#workspace-content" onClick={event => {event.preventDefault(); document.getElementById('workspace-content')?.focus();}}>Skip to workspace</a>
        <aside className={`rail ${navOpen ? 'rail-open' : ''}`} aria-label="Application sidebar">
            <a className="brand" href="#overview" onClick={e => {e.preventDefault(); navigate('overview');}}><span className="brand-icon"><Icon name="scan" size={23} /></span>
                <span>CADInspect<span className="brand-ai"> AI</span><small>Inspection workstation</small></span></a>
            <nav aria-label="Workspace navigation">{navigation.map(group => <div className="nav-group" key={group.name}>
                <span className="nav-caption">{group.name}</span>{group.items.map(([id, text, icon]) =>
                    <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined} onClick={e => {e.preventDefault(); navigate(id);}}>
                        <Icon name={icon as IconName} size={17} /><span>{text}</span></a>)}</div>)}</nav>
            <div className="rail-foot"><div><i className={health ? 'connection online' : 'connection'} />{health ? 'API connected' : catalogLoading ? 'Connecting' : 'API offline'}</div>
                <span>Local workstation <b>v2.0</b></span></div>
        </aside>
        {navOpen && <button type="button" className="rail-scrim" aria-label="Close navigation" onClick={() => setNavOpen(false)} />}
        <div className="main-shell">
            <header className="topbar">
                <button className="icon-button mobile-nav" aria-label="Toggle navigation" aria-expanded={navOpen} onClick={() => setNavOpen(!navOpen)}><Icon name="menu" /></button>
                <div className="breadcrumb"><span>Workspace</span><Icon name="chevron" size={13} /><strong>{active[1]}</strong></div>
                <div className="top-actions">
                    <button className="icon-button quiet" title="Refresh workspace" aria-label="Refresh workspace" onClick={refreshAll}><Icon name="refresh" size={16} /></button>
                    <button className="button primary" onClick={() => navigate('datasets')}><Icon name="plus" size={17} /><span>New inspection</span></button>
                </div>
            </header>
            <main id="workspace-content" tabIndex={-1} className={`workspace page-${page}`}>
                <div className="page-heading"><div><h1>{title}</h1><p>{descriptions[page]}</p></div>
                    {page === 'studio' && run?.status === 'completed' && <a className="button" href={BASE+'/api/runs/'+encodeURIComponent(run.id)+'/report'} target="_blank" rel="noreferrer">
                        <Icon name="external" size={15} />JSON report</a>}
                </div>
                {catalogError && <Message error>{catalogError} <button className="text-button" onClick={refreshAll}>Retry</button></Message>}
                {scope && <div className="scope-bar"><label>Inspection run<select value={runId} onChange={e => chooseRun(e.target.value)}>
                    <option value="">Select a run</option>{runs.map(item => <option key={item.id} value={item.id}>{item.profile} · {item.id.slice(0,8)} · {item.status}</option>)}</select></label>
                    <label>Image<select value={imageSummary?.image_id ?? ''} disabled={!run?.summary?.length} onChange={e => {setImageId(e.target.value);setComponent(null);}}>
                        {!run?.summary?.length && <option value="">No images available</option>}
                        {(run?.summary ?? []).map(item => <option key={item.image_id} value={item.image_id}>{item.assembly_id} / {item.image}</option>)}</select></label>
                    {run && <Badge value={run.status} />}
                </div>}
                {scope && !image && (run && run.status !== 'completed' ? <RunProgress run={run} /> : imageState?.path === path && path && imageState.error
                    ? <Message error>{imageState.error} <button className="text-button" onClick={() => setImageRevision(x => x + 1)}>Retry</button></Message>
                    : path || catalogLoading ? <Loading label="Loading inspection evidence…" />
                    : <Empty title="No inspection selected" icon="scan"><button className="button" onClick={() => navigate('datasets')}>Configure an inspection</button></Empty>)}
                {scope && path && imageState?.path === path && imageState.artifactError && <Message error>{imageState.artifactError}</Message>}
                {page === 'overview' && <Overview runs={runs} datasets={datasets} health={health} system={system} benchmarks={benchmarks} loading={catalogLoading}
                    onOpen={openRun} onHistory={() => navigate('history')} onResearch={() => navigate('research')} />}
                {page === 'studio' && image && <Studio key={path} record={image} artifacts={artifacts} path={path} selectedId={component} onSelect={setComponent} />}
                {page === 'geometry' && image && <GeometryView key={path} record={image} artifacts={artifacts} path={path} component={component} onSelect={setComponent} onStudio={() => navigate('studio')} />}
                {page === 'agent' && image && <AgentView key={path} trace={image.trace} components={image.report.components} onComponent={id => {setComponent(id);navigate('studio');}} />}
                {page === 'research' && <ResearchView benchmarks={benchmarks} error={supplementalError} onRetry={refreshAll} />}
                {page === 'datasets' && <DatasetsView datasets={datasets} online={Boolean(health)} onRefresh={() => void refresh()} onRun={openRun} />}
                {page === 'history' && <HistoryView runs={runs} datasets={datasets} loading={catalogLoading} onOpen={openRun} />}
                {page === 'diagnostics' && <DiagnosticsView info={system} health={health} error={supplementalError} onRefresh={refreshAll} />}
                {page === 'copilot' && <Copilot runs={runs} runId={runId} imageId={imageSummary?.image_id ?? ''} componentId={component} />}
            </main>
        </div>
    </div>;
}
