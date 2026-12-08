import { expectedBox } from './api.ts';
import type { Component, Data, Run } from './api.ts';

export const states = ['PRESENT', 'MISSING', 'ANOMALOUS', 'UNCERTAIN', 'NOT_VISIBLE'] as const;
export const stateLabels: Record<string, string> = {
    PRESENT: 'Present', MISSING: 'Missing', ANOMALOUS: 'Anomalous', UNCERTAIN: 'Uncertain', NOT_VISIBLE: 'Not visible',
    REVIEW_UNCERTAIN: 'Uncertain screen', WITHIN_SCREENING_LIMIT: 'Within screen', REVIEW_DEVIATION: 'Review deviation',
    NOT_MEASURED: 'Not measured', NOT_ASSESSABLE: 'Not assessable',
    langgraph: 'LangGraph', dino: 'DINO', sam: 'SAM', cuda: 'CUDA', cpu: 'CPU',
};

export function label(value: string) {
    const readable = value === value.toUpperCase() ? value.toLowerCase() : value;
    return stateLabels[value] ?? readable.replaceAll('_', ' ').replace(/(^|\s)\w/g, match => match.toUpperCase());
}

export function runCounts(run?: Run) {
    const result: Record<string, number> = {};
    for (const image of run?.summary ?? []) {
        for (const [key, value] of Object.entries(image.counts)) result[key] = (result[key] ?? 0) + value;
    }
    return result;
}

export function hitRegion(rows: Component[], alignment: Data, frame: 'cad' | 'real', x: number, y: number) {
    let closest: Component | undefined;
    let smallest = Infinity;
    for (const row of rows) {
        const box = expectedBox(row, alignment, frame);
        if (!box) continue;
        const [left, top, width, height] = box;
        if (x >= left && x < left + width && y >= top && y < top + height && width * height < smallest) {
            smallest = width * height;
            closest = row;
        }
    }
    return closest;
}

export function metricNumber(value: unknown) {
    if (typeof value !== 'number' && (typeof value !== 'string' || !value.trim())) return undefined;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : undefined;
}

export function safeCitation(path?: string) {
    return path && /^\/api\/runs\/[0-9a-f]{32}(?:\/[a-z0-9_-]+)*$/i.test(path) ? path : undefined;
}

export function dateTime(value?: string) {
    if (!value) return '—';
    return new Date(value).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

export function fileSize(bytes: number) {
    return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KiB` : `${(bytes / 1024 / 1024).toFixed(1)} MiB`;
}
