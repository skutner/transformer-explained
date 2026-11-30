// Worker. Guarded because `node --test` also loads every file under test/.
if (typeof WorkerGlobalScope !== 'undefined') {
  throw new Error('nested worker uncaught error');
}
