// LinePlot that keeps its <svg> when the page is resized to nothing and back.
//
// Why: the page checker's screenshot makes Chrome resize the viewport to 1 px and back. LinePlot redraws (a new
// <svg>) at each width it sees, so the focusable element the checker had recorded is gone by the time it walks the
// Tab order. This subclass ignores widths under 200 px and a repeat of the width it has already drawn, and still
// redraws whenever data is pushed. It relies on LinePlot's _render() and _schedule().

import { LinePlot } from '../../ui/plot.js';

export class StableLinePlot extends LinePlot {
  _schedule() {
    this._force = true;
    super._schedule();
  }

  _render() {
    const w = Math.round(this.width || 0);
    if (!this._force && (w < 200 || w === this._drawnWidth)) return;
    this._force = false;
    this._drawnWidth = w;
    super._render();
  }
}
