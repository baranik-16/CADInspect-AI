export type Profile = 'classical' | 'adaptive' | 'exhaustive';
export type Status = 'queued' | 'running' | 'completed' | 'failed';
export type Data = Record<string, unknown>;
export interface Dataset {
    id: string;
    name: string;
    created_at: string;
    inventory: Assembly[];
}
export interface Assembly {
    assembly_id: string;
    width: number;
    height: number;
    images: string[];
    components: Data[];
}
export interface ImageSummary {
    image_id: string;
    assembly_id: string;
    image: string;
    overall: string;
    elapsed_seconds: number;
    counts: Record<string, number>;
    presence_counts: Record<string, number>;
    alignment: Data;
}
export interface Run {
    id: string;
    dataset_id: string;
    profile: Profile;
    status: Status;
    stage: string;
    created_at: string;
    updated_at: string;
    summary: ImageSummary[] | null;
    error: string | null;
    request: Data;
}
export interface Component {
    stencil_id: number;
    name: string;
    presence: string;
    visibility: string;
    status: string;
    anomaly?:string;
    position?:string;
    dimension?:string;
    reason: string;
    evidence?: Data;
    expected_regions?: { cad_bbox_xywh: number[] | null; photo_bbox_xywh: number[] | null };
    vision?: Data;
    fusion?: Data;
    agent?: Data;
}
function validBox(value: unknown): value is number[] {
    return Array.isArray(value) && value.length === 4 && value.every(Number.isFinite) && value[2] > 0 && value[3] > 0;
}
export function expectedBox(component: Component | undefined, alignment: Data | undefined, frame: 'cad' | 'real') {
    if (!component || component.visibility === 'NOT_VISIBLE' || (frame === 'real' && alignment?.accepted !== true)) return;
    if (component.expected_regions) {
        const box = frame === 'cad' ? component.expected_regions.cad_bbox_xywh : component.expected_regions.photo_bbox_xywh;
        return validBox(box) ? box : undefined;
    }
    const box = component.evidence?.bbox_xywh;
    if (alignment?.accepted !== true || !validBox(box)) return;
    if (frame === 'real') return box;
    const [x, y, w, h] = box;
    return [x - Number(alignment.dx ?? 0), y - Number(alignment.dy ?? 0), w, h];
}
export interface Geometry extends Data {
    stencil_id: number;
    name: string;
    geometry_state: string;
    displacement_px: number | null;
    equivalent_diameter_ratio: number | null;
    position_flag: string | null;
    size_flag: string | null;
}
export interface ImageRecord {
    id: string;
    report: ImageSummary & {
        components: Component[];
    };
    geometry: Geometry[] | null;
    trace: Data | null;
    graph: Data | null;
}
export interface Review {
    id: number;
    decision: string;
    reviewer: string;
    note: string;
    created_at: string;
}
export interface ComponentDetail {
    component: Component;
    geometry: Geometry | null;
    reviews: Review[];
}
export const BASE = (process.env.NEXT_PUBLIC_API_BASE || 'http://127.0.0.1:8000').replace(/\/$/, '');
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(BASE + path, { cache: 'no-store', ...init });
    if (!response.ok) {
        let message = `HTTP ${response.status}`;
        try {
            const body = await response.json();
            message += ': ' + (typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail));
        }
        catch { }
        throw new Error(message);
    }
    return response.json() as Promise<T>;
}
export const post = <T>(path: string, body: unknown) => api<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export const imagePath = (run: string, image: string) => `/api/runs/${encodeURIComponent(run)}/images/${encodeURIComponent(image)}`;
export const artifactUrl = (path: string, name: string) => BASE + path + '/artifacts/' + name.split('/').map(encodeURIComponent).join('/');
export function tally(rows: Component[]) { return rows.reduce<Record<string, number>>((acc, r) => { acc[r.status] = (acc[r.status] || 0) + 1; return acc; }, {}); }
export function filterComponents(rows: Component[], query: string, status: string) { const q = query.trim().toLowerCase(); return rows.filter(r => (status === 'ALL' || r.status === status) && (`${r.stencil_id} ${r.name} ${r.reason}`.toLowerCase().includes(q))); }
export function fmt(v: unknown, digits = 2) { return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—'; }
export function display(v: unknown): string { if (v === null || v === undefined)
    return '—'; if (typeof v === 'number')
    return Number.isInteger(v) ? String(v) : fmt(v, 4); return typeof v === 'object' ? JSON.stringify(v) : String(v); }
