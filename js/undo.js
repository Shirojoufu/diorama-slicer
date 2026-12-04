// Undo history that keeps only what changed. The newest step holds a full copy of the array
// as it was before the edit (the edit hasn't happened yet, so its extent isn't known); as soon
// as another step is added, that copy shrinks to the changed positions and their old values.
// A 25-step history of a 12-megapixel edit map is then tens of kilobytes, not 300 MB.

export class History {
  constructor(limit = 25) { this.limit = limit; this.steps = []; }

  get length() { return this.steps.length; }

  /** Call just before changing `current` (a typed array). */
  push(current, tag) {
    this.compact(current);
    this.steps.push({ full: current.slice(), tag });
    if (this.steps.length > this.limit) this.steps.shift();
  }

  /** A step that changes nothing here (its change is recorded elsewhere), e.g. a move to another layer. */
  mark(current, tag) {
    this.compact(current);
    this.steps.push({ tag });
    if (this.steps.length > this.limit) this.steps.shift();
  }

  /** The newest step's tag, or undefined. */
  peek() { return this.steps.at(-1)?.tag; }

  /**
   * Turn the newest full copy into runs of changes against `current` (its after-state): each
   * run is a start, a length and the single value those positions held before. Edits are
   * blobs (a picked object, a brush stroke), so a run per row of the blob covers them.
   */
  compact(current) {
    const top = this.steps.at(-1);
    if (!top?.full) return;
    const old = top.full, starts = [], lens = [], vals = [];
    for (let p = 0, N = old.length; p < N; p++) {
      if (old[p] === current[p]) continue;
      const v = old[p], start = p;
      while (p + 1 < N && old[p + 1] !== current[p + 1] && old[p + 1] === v) p++;
      starts.push(start); lens.push(p - start + 1); vals.push(v);
    }
    this.steps[this.steps.length - 1] = {
      starts: Uint32Array.from(starts), lens: Uint32Array.from(lens), vals: old.constructor.from(vals), tag: top.tag,
    };
  }

  /** Undo the newest step into `current` (changed in place). Returns its tag, or null if empty. */
  undo(current) {
    const s = this.steps.pop();
    if (!s) return null;
    if (s.full) current.set(s.full);
    else if (s.starts) for (let k = 0; k < s.starts.length; k++) current.fill(s.vals[k], s.starts[k], s.starts[k] + s.lens[k]);
    return s.tag ?? true;
  }

  /** Forget the newest step without applying it (the edit turned out to change nothing). */
  drop() { this.steps.pop(); }

  clear() { this.steps = []; }

  /** Bytes held, for checking. */
  get bytes() { return this.steps.reduce((a, s) => a + (s.full?.byteLength ?? 0) + (s.starts?.byteLength ?? 0) * 2 + (s.vals?.byteLength ?? 0), 0); }
}
