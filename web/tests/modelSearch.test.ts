import assert from 'node:assert/strict';
import test from 'node:test';
import { filterModels } from '../src/lib/modelSearch.ts';

const carbon = { label: 'gemini-4-carbon+google-ai-studio@low-t0.7', provider: 'google' };
const neon = { label: 'gemini-4-neon+google-ai-studio@low-t0.7', provider: 'google' };
const opus = { label: 'claude-opus-5.6@low-t1.0', provider: 'anthropic' };
const models = [carbon, opus, neon, { label: 'claude-opus-4.5@none-t0.7', provider: 'anthropic' }];

test('matches displayed names and identifiers in rank order', () => {
  for (const query of ['Gemini 4', 'gemini-4', 'GEMINI_4', '  4  Gemini  ']) {
    assert.deepEqual(filterModels(models, query), [carbon, neon]);
  }
  assert.deepEqual(filterModels(models, carbon.label), [carbon]);
});

test('requires every term in any order across the label and provider', () => {
  assert.deepEqual(filterModels(models, 'carbon gemini'), [carbon]);
  assert.deepEqual(filterModels(models, 'Anthropic 5.6'), [opus]);
  assert.deepEqual(filterModels(models, 'carbon neon'), []);
});

// Value: protects=integer searches exclude unnumbered models and longer major versions;
// fails_when=numeric matching assumes digits exist or accepts 50 for 5;
// why_new=the existing examples all have single-digit major versions;
// seam=none; no_claim=rendered leaderboard behavior
test('distinguishes major versions from decimal suffixes and longer numbers', () => {
  const unnumbered = { label: 'claude-opus', provider: 'anthropic' };
  const later = { label: 'claude-opus-50', provider: 'anthropic' };
  assert.deepEqual(filterModels([...models, unnumbered, later], 'Opus 5'), [opus]);
});

test('clearing the query restores all models', () => {
  assert.deepEqual(filterModels(models, '  '), models);
});

test('a pasted configuration identifies only that row', () => {
  const exact = { label: 'claude-opus-5@none-t0.7', provider: 'anthropic' };
  assert.deepEqual(filterModels([...models, exact], exact.label), [exact]);
});

test('version searches ignore temperatures but explicit temperature searches still work', () => {
  assert.deepEqual(filterModels(models, 'Opus 1'), []);
  assert.deepEqual(filterModels(models, 'Gemini-0'), []);
  assert.deepEqual(filterModels(models, 'opus t1.0'), [opus]);
});
