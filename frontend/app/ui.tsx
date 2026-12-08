import type { CSSProperties, ReactNode } from 'react';
import { display } from '../lib/api';
import type { Data, Run } from '../lib/api';
import { label, states } from '../lib/workstation';

const icons = {
    scan: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5m3-3h10m-5-5v10',
    overview: 'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
    database: 'M4 6a8 3 0 1 0 16 0A8 3 0 0 0 4 6zm0 0v12c0 4 16 4 16 0V6M4 12c0 4 16 4 16 0',
    geometry: 'M3 19 17 5l4 4L7 23zM8 14l2 2m1-5 2 2m1-5 2 2',
    agent: 'M4 4h5v5H4zm11 0h5v5h-5zm-5 11h5v5h-5zm-.5-8h5M7 9v3h5.5v3m5-6v3h-5',
    chart: 'M4 4v16h16M8 16v-4m4 4V9m4 7V6m4 10v-6',
    history: 'M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v5l3 2',
    health: 'M3 12h4l3-7 4 14 3-7h4',
    chat: 'M4 4h16l1 2v10l-2 2H9l-5 3V6zm4 5h8m-8 4h5',
    plus: 'M12 5v14M5 12h14', arrow: 'M4 12h15m-6-6 6 6-6 6', chevron: 'm9 5 7 7-7 7',
    refresh: 'M20 8a8 8 0 0 0-14-2L3 9m0-5v5h5m-4 7a8 8 0 0 0 14 2l3-3m0 5v-5h-5',
    search: 'M10 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12zm5 11 5 5',
    layers: 'm12 3 9 5-9 5-9-5zm-9 9 9 5 9-5m-18 4 9 5 9-5',
    expand: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
    download: 'M12 3v12m-4-4 4 4 4-4M4 15v5h16v-5',
    external: 'M13 4h7v7m0-7-9 9m7 0v7H4V6h7',
    fit: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5m4-3h8m-4-4v8',
    reset: 'M5 9a8 8 0 1 1-1 5M4 4v6h6', minus: 'M5 12h14',
    warning: 'M12 4 3 20h18zm0 5v5m0 3h.01', box: 'm3 7 9-4 9 4v10l-9 4-9-4zm0 0 9 4 9-4m-9 4v10',
    link: 'M10 7 13 4a4 4 0 0 1 6 6l-3 3m-2 4-3 3a4 4 0 0 1-6-6l3-3m1 4 6-6',
    send: 'm3 4 18 8-18 8 4-8zm4 8h14', close: 'm6 6 12 12M18 6 6 18', check: 'm5 12 4 4L19 6',
    clock: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zm0 4v5l4 2', menu: 'M4 6h16M4 12h16M4 18h16',
} as const;
export type IconName = keyof typeof icons;

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
    return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
        strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round"><path d={icons[name]} /></svg>;
}

export function Badge({ value }: { value: string }) {
    return <span className="badge" data-tone={value.toLowerCase()}><i aria-hidden="true" />{label(value)}</span>;
}

export function Panel({ title, icon, action, children, className = '' }: {
    title: string; icon?: IconName; action?: ReactNode; children: ReactNode; className?: string;
}) {
    return <section className={`panel ${className}`}><div className="panel-heading">
        <h2>{icon && <Icon name={icon} size={16} />}{title}</h2>{action}</div>{children}</section>;
}

export function Empty({ title, children, icon = 'box' }: { title: string; children?: ReactNode; icon?: IconName }) {
    return <div className="empty-state"><span className="empty-icon"><Icon name={icon} size={21} /></span><h3>{title}</h3>
        {children && <div className="muted">{children}</div>}</div>;
}

export function Message({ children, error = false }: { children: ReactNode; error?: boolean }) {
    return <div className={error ? 'notice notice-error' : 'notice'} role={error ? 'alert' : undefined}><Icon name="warning" size={16} /><div>{children}</div></div>;
}

export function Loading({ label: title }: { label: string }) {
    return <div className="loading-view" role="status"><span className="spinner" />{title}</div>;
}

export function Fields({ data }: { data?: Data | null }) {
    if (!data || !Object.keys(data).length) return <p className="muted">No evidence recorded.</p>;
    return <dl className="fields">{Object.entries(data).map(([key, value]) =>
        <div key={key}><dt>{label(key)}</dt><dd>{display(value)}</dd></div>)}</dl>;
}

export function StatusStrip({ counts }: { counts: Record<string, number> }) {
    const total = Object.values(counts).reduce((sum, count) => sum + count, 0);
    return <div className="status-distribution">
        <div className="distribution-track" role="img" aria-label={states.map(state => `${label(state)} ${counts[state] ?? 0}`).join(', ')}>
            {states.filter(state => counts[state]).map(state => <span key={state} data-tone={state.toLowerCase()}
                style={{ '--portion': `${100 * counts[state] / total}%` } as CSSProperties} />)}
        </div>
        <div className="distribution-labels">{states.map(state => <span key={state} data-tone={state.toLowerCase()}>
            <i />{label(state)} <b>{counts[state] ?? 0}</b></span>)}</div>
    </div>;
}

export function RunProgress({ run }: { run: Run }) {
    const progress = run.progress;
    return <div className="run-progress"><div><Badge value={run.status} /><span>{label(run.stage)}</span></div>
        {progress && progress.total_images > 0 && <><progress aria-label="Images processed in current stage" max={progress.total_images} value={progress.completed_images} />
            <small>{progress.completed_images} / {progress.total_images} images in this stage</small></>}
        {run.error && <Message error>{run.error}</Message>}
    </div>;
}
