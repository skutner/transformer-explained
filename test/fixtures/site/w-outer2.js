// Worker. Guarded because `node --test` also loads every file under test/.
if (typeof WorkerGlobalScope !== 'undefined') {
  new Worker('w-inner2.js');
}
