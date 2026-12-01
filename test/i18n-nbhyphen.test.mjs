// The non-breaking hyphen pass for Romanian text (tools/i18n-nbhyphen.mjs).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { nbText, nbHtml, nbTable, NBH } from '../tools/i18n-nbhyphen.mjs';

const nb = (s) => s.replaceAll('~', NBH);

test('short joins become non-breaking; digits and long compounds do not', () => {
  assert.equal(nbText('id-urile MLP-ului i-a într-o'), nb('id~urile MLP~ului i~a într~o'));
  assert.equal(nbText('1e-8 GPT-2'), '1e-8 GPT-2');
  assert.equal(nbText('transformer-ului'), nb('transformer~ului'));
  assert.equal(nbText('cross-entropy'), 'cross-entropy');
  assert.equal(nbText(nbText('id-uri')), nb('id~uri'), 'idempotent');
});

test('only Romanian HTML text outside code and TeX is changed', () => {
  const html = '<p lang="en">id-uri</p><p lang="ro">id-ul <code>a-b</code> <span class="tex">x_{i-a}</span> <a href="x-y.html">MLP-ul</a></p>';
  assert.equal(nbHtml(html), nb('<p lang="en">id-uri</p><p lang="ro">id~ul <code>a-b</code> <span class="tex">x_{i-a}</span> <a href="x-y.html">MLP~ul</a></p>'));
});

test('only ro strings of a table, never placeholders', () => {
  assert.equal(nbTable("'k': { en: 'id-uri', ro: 'Id-ul {n_x} și MLP-ul' },"), nb("'k': { en: 'id-uri', ro: 'Id~ul {n_x} și MLP~ul' },"));
});
