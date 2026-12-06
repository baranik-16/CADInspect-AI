/** Read-only contract check against a running Phase 7 API and persisted reports. */
import assert from 'node:assert/strict';
import {api,artifactUrl,imagePath,tally,BASE} from '../lib/api.ts';
import type {Data,Dataset,Run,ImageRecord,ComponentDetail} from '../lib/api.ts';
const health=await api<Data>('/api/health');
assert.equal(health.status,'ok');
const datasets=await api<Dataset[]>('/api/datasets');
const runs=await api<Run[]>('/api/runs');
assert.ok(Array.isArray(datasets)&&Array.isArray(runs));
console.log(`${datasets.length} registered datasets; ${runs.length} stored runs`);
const completed=runs.filter(r=>r.status==='completed');
assert.ok(completed.length,'Complete an inspection before running this smoke check');
for(const run of completed.slice(0,10)) {
    assert.ok(datasets.some(d=>d.id===run.dataset_id));
    const summary=await api<NonNullable<Run['summary']>>(`/api/runs/${run.id}/images`);
    assert.ok(summary.length);
    for(const entry of summary) {
        const path=imagePath(run.id,entry.image_id);
        const image=await api<ImageRecord>(path);
        assert.equal(image.report.image,entry.image);
        assert.deepEqual(tally(image.report.components),entry.counts);
        const artifacts=await api<string[]>(path+'/artifacts');
        assert.ok(artifacts.includes('cad_original.png')&&artifacts.includes('real_original.png'));
        const row=image.report.components[0];
        assert.ok(row);
        const detail=await api<ComponentDetail>(path+'/components/'+row.stencil_id);
        assert.equal(detail.component.stencil_id,row.stencil_id);
        assert.ok(Array.isArray(detail.reviews));
        const response=await fetch(artifactUrl(path,'real_original.png'),{headers:{Origin:'http://127.0.0.1:3000'}});
        assert.ok(response.ok);
        assert.equal(response.headers.get('content-type'),'image/png');
        assert.equal(response.headers.get('access-control-allow-origin'),'http://127.0.0.1:3000');
        await response.body?.cancel();
        console.log(`${run.profile} / ${entry.image_id}: ${image.report.components.length} components, ${artifacts.length} artifacts`);
    }
}
const benchmarks=await api<Record<string,Data[]|null>>('/api/benchmarks');
assert.ok('agent' in benchmarks&&'geometry' in benchmarks);
console.log('API contract and artifact smoke checks passed:',BASE);
