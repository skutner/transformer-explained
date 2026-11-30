// Worker. Guarded because `node --test` also loads every file under test/.
if (typeof WorkerGlobalScope !== 'undefined') {
  postMessage('inner ran');
}
