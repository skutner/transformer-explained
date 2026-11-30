// Module worker importing a file that does not exist. Guarded as above.
if (typeof WorkerGlobalScope !== 'undefined') {
  await import('./missing-dep.js');
}
