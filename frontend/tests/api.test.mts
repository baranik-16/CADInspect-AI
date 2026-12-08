import { test } from 'node:test';
import assert from 'node:assert/strict';
import { filterComponents, tally, fmt, artifactUrl, imagePath, api, expectedBox } from '../lib/api.ts';
import type { Component } from '../lib/api.ts';
import { hitRegion, metricNumber, safeCitation } from '../lib/workstation.ts';
const rows: Component[] = [{ stencil_id: 1, name: 'Washer', presence: 'PRESENT', status: 'PRESENT', visibility: 'VISIBLE', reason: 'Edge support' }, { stencil_id: 2, name: 'Bolt', presence: 'MISSING', status: 'MISSING', visibility: 'VISIBLE', reason: 'Empty region' }, { stencil_id: 3, name: 'Nut', presence: 'NOT_ASSESSABLE', status: 'NOT_VISIBLE', visibility: 'NOT_VISIBLE', reason: 'Not visible' }];
test('counts preserve missing and not visible distinction', () => assert.deepEqual(tally(rows), { PRESENT: 1, MISSING: 1, NOT_VISIBLE: 1 }));
test('component search and status combine', () => { assert.equal(filterComponents(rows, 'bolt', 'MISSING').length, 1); assert.equal(filterComponents(rows, 'bolt', 'PRESENT').length, 0); });
test('unavailable numeric value is not zero', () => assert.equal(fmt(null), '—'));
test('selection uses the boxes in the two original image frames', () => {
    const component = { ...rows[1], expected_regions: { cad_bbox_xywh: [12, 8, 34, 25], photo_bbox_xywh: [19, 10, 38, 32] } };
    assert.deepEqual(expectedBox(component, { accepted: true, dx: 4, dy: 3 }, 'real'), [19, 10, 38, 32]);
    assert.deepEqual(expectedBox(component, { accepted: true, dx: 4, dy: 3 }, 'cad'), [12, 8, 34, 25]);
    assert.equal(expectedBox(component, { accepted: false }, 'real'), undefined);
});
test('legacy saved records retain translation-based selection', () => {
    const component = { ...rows[1], evidence: { bbox_xywh: [20, 30, 40, 50] } };
    assert.deepEqual(expectedBox(component, { accepted: true, dx: 3, dy: -2 }, 'cad'), [17, 32, 40, 50]);
    assert.deepEqual(expectedBox(component, { accepted: true }, 'real'), [20, 30, 40, 50]);
});
test('artifact paths preserve nested evidence names', () => assert.ok(artifactUrl(imagePath('abc', '0002'), 'vision/10/candidate_mask.png').endsWith('/abc/images/0002/artifacts/vision/10/candidate_mask.png')));
test('overlapping projected regions select the smaller component in the selected frame', () => {
    const assembly = { ...rows[0], expected_regions: { cad_bbox_xywh: [0, 0, 100, 100], photo_bbox_xywh: [10, 10, 100, 100] } };
    const bolt = { ...rows[1], expected_regions: { cad_bbox_xywh: [5, 5, 10, 10], photo_bbox_xywh: [60, 60, 10, 10] } };
    assert.equal(hitRegion([assembly, bolt], { accepted: true }, 'real', 65, 65)?.stencil_id, bolt.stencil_id);
    assert.equal(hitRegion([assembly, bolt], { accepted: true }, 'cad', 65, 65)?.stencil_id, assembly.stencil_id);
    assert.equal(hitRegion([assembly, bolt], { accepted: false }, 'real', 65, 65), undefined);
});
test('research chart values keep zeros and negative numbers but omit blanks', () => {
    assert.equal(metricNumber('0'), 0);
    assert.equal(metricNumber(-.125), -.125);
    assert.equal(metricNumber('  '), undefined);
    assert.equal(metricNumber(null), undefined);
});
test('evidence citations are restricted to relative run endpoints', () => {
    const path = '/api/runs/298bcac7aed14212a96d4a770e2bc44a/images/0005/components/31';
    assert.equal(safeCitation(path), path);
    assert.equal(safeCitation('https://example.invalid'+path), undefined);
    assert.equal(safeCitation(path+'/../artifacts'), undefined);
});
test('API failure exposes server detail', async () => { const original = globalThis.fetch; globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'Run is not completed' }), { status: 409 }); try {
    await assert.rejects(api('/api/runs/abc'), /409: Run is not completed/);
}
finally {
    globalThis.fetch = original;
} });
