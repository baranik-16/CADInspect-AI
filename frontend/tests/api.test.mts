import { test } from 'node:test';
import assert from 'node:assert/strict';
import { filterComponents, tally, fmt, artifactUrl, imagePath, api } from '../lib/api.ts';
import type { Component } from '../lib/api.ts';
const rows: Component[] = [{ stencil_id: 1, name: 'Washer', presence: 'PRESENT', status: 'PRESENT', visibility: 'VISIBLE', reason: 'Edge support' }, { stencil_id: 2, name: 'Bolt', presence: 'MISSING', status: 'MISSING', visibility: 'VISIBLE', reason: 'Empty region' }, { stencil_id: 3, name: 'Nut', presence: 'NOT_ASSESSABLE', status: 'NOT_VISIBLE', visibility: 'NOT_VISIBLE', reason: 'Not visible' }];
test('counts preserve missing and not visible distinction', () => assert.deepEqual(tally(rows), { PRESENT: 1, MISSING: 1, NOT_VISIBLE: 1 }));
test('component search and status combine', () => { assert.equal(filterComponents(rows, 'bolt', 'MISSING').length, 1); assert.equal(filterComponents(rows, 'bolt', 'PRESENT').length, 0); });
test('unavailable numeric value is not zero', () => assert.equal(fmt(null), '—'));
test('artifact paths preserve nested evidence names', () => assert.ok(artifactUrl(imagePath('abc', '0002'), 'vision/10/candidate_mask.png').endsWith('/abc/images/0002/artifacts/vision/10/candidate_mask.png')));
test('API failure exposes server detail', async () => { const original = globalThis.fetch; globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'Run is not completed' }), { status: 409 }); try {
    await assert.rejects(api('/api/runs/abc'), /409: Run is not completed/);
}
finally {
    globalThis.fetch = original;
} });
