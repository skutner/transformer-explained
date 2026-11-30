// Worker. Guarded because `node --test` also loads every file under test/.
if (typeof WorkerGlobalScope !== 'undefined') {
  const w = new Worker('w-inner3.js');
  w.onmessage = (e) => postMessage(e.data);
}
