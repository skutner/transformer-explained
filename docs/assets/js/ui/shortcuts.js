// Global keyboard shortcuts. `?` opens the list. page.js registers `/` (focus chapter search);
// widgets add their own with registerShortcut(key, label, fn). The most recently registered
// handler for a key wins, and it is skipped while the user is typing in a field.

import { h } from './util.js';
import { t, onLangChange } from './i18n.js';
import shell from '../i18n/shell.js';

const entries = [];
let dialog = null;

/**
 * registerShortcut('ArrowLeft', 'Step back', fn, { group, when, labelKey }) -> unregister()
 * `key` is a KeyboardEvent.key value ('/', '?', 'ArrowLeft', ' ' for Space). `label` is shown in the list;
 * pass a function to translate it lazily.
 */
export function registerShortcut(key, label, fn, { group = 'widget', when } = {}) {
  const entry = { key, label, fn, group, when };
  entries.push(entry);
  return () => { const i = entries.indexOf(entry); if (i >= 0) entries.splice(i, 1); };
}

const KEY_NAMES = { ' ': 'Space', ArrowLeft: '←', ArrowRight: '→', ArrowUp: '↑', ArrowDown: '↓', Escape: 'Esc' };

function isTyping(target) {
  if (!(target instanceof Element)) return false;
  return !!target.closest('input, textarea, select, [contenteditable=""], [contenteditable="true"]');
}

document.addEventListener('keydown', (e) => {
  if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
  if (isTyping(e.target)) return;
  if (e.key === ' ' && e.target instanceof Element && e.target.closest('button, a, summary, [role="button"], [role="switch"], [role="radio"]')) return;
  for (let i = entries.length - 1; i >= 0; i--) {
    const en = entries[i];
    if (en.key !== e.key) continue;
    if (en.when && !en.when()) continue;
    e.preventDefault();
    en.fn(e);
    return;
  }
});

registerShortcut('?', () => t(shell, 'shell-sc-help'), () => openShortcuts(), { group: 'site' });

const label = (en) => (typeof en.label === 'function' ? en.label() : en.label);

/** Opens the list of shortcuts in a modal dialog. */
export function openShortcuts() {
  if (dialog?.open) return;
  const groups = [['site', t(shell, 'shell-sc-group-site')], ['widget', t(shell, 'shell-sc-group-widget')]];
  const body = h('div', { class: 'sc-body' });
  for (const [gid, gname] of groups) {
    const rows = entries.filter((e) => e.group === gid);
    // Merge entries that share a label (e.g. ← and → both "step") would be nice; keep one row per key.
    if (!rows.length) continue;
    body.append(h('h3', { class: 'sc-group', text: gname }),
      h('dl', { class: 'sc-list' }, rows.map((e) => [
        h('dt', {}, h('kbd', { text: KEY_NAMES[e.key] || e.key })),
        h('dd', { text: label(e) }),
      ])));
  }
  const closeBtn = h('button', { type: 'button', class: 'btn', text: t(shell, 'shell-shortcuts-close') });
  dialog = h('dialog', { class: 'shortcuts-dialog', 'aria-labelledby': 'sc-title' },
    h('h2', { id: 'sc-title', class: 'sc-title', text: t(shell, 'shell-shortcuts') }), body,
    h('div', { class: 'sc-foot' }, closeBtn));
  closeBtn.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });
  const opener = document.activeElement;
  dialog.addEventListener('close', () => { dialog.remove(); dialog = null; opener?.focus?.({ preventScroll: true }); });
  document.body.append(dialog);
  dialog.showModal();
}

onLangChange(() => { if (dialog?.open) { dialog.close(); } });
