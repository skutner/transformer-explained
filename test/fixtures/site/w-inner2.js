// Worker. Guarded because `node --test` also loads every file under test/.
if (typeof WorkerGlobalScope !== 'undefined') {
  fetch('nested-missing.txt');
}
