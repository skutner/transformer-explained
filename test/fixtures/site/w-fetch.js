// Worker: fetch of a missing file. Guarded because `node --test` also loads every file under test/.
if (typeof WorkerGlobalScope !== 'undefined') {
  fetch('missing-training-text.txt').then((r) => postMessage(r.status));
}
