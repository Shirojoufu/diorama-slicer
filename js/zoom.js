// Zoom and pan for an element inside a clipping container: wheel zooms around the pointer,
// middle-drag or Space+drag pans, two fingers pinch and pan on touch screens, and a small
// − / % / + / Fit bar sits in the container's corner. It works with a CSS transform, so code
// that maps the pointer through getBoundingClientRect() keeps hitting the right pixel.

let spaceDown = false;
addEventListener('keydown', (e) => { if (e.code === 'Space' && !e.target.matches('input, select, textarea, button')) { spaceDown = true; if (e.target === document.body) e.preventDefault(); } });
addEventListener('keyup', (e) => { if (e.code === 'Space') spaceDown = false; });
addEventListener('blur', () => { spaceDown = false; });

export class Zoom {
  /**
   * @param {HTMLElement} el the element to zoom (picture canvas or its wrapper)
   * @param {HTMLElement} box the container that receives wheel/pointer events and clips
   * @param {() => void} [onChange] called after every zoom or pan
   */
  constructor(el, box, onChange) {
    Object.assign(this, { el, box, onChange, z: 1, tx: 0, ty: 0, max: 16 });
    this.pointers = new Map();
    this.bar = document.createElement('div');
    this.bar.className = 'zoomBar';
    this.bar.innerHTML = '<button data-z="out" title="Zoom out">−</button><span class="pct">100%</span><button data-z="in" title="Zoom in (or scroll)">+</button><button data-z="fit" title="Fit the whole picture">Fit</button>';
    box.appendChild(this.bar);
    this.bar.addEventListener('pointerdown', (e) => e.stopPropagation());
    this.bar.onclick = (e) => {
      const k = e.target.dataset?.z;
      if (k === 'fit') this.reset();
      else if (k) this.zoomAt(k === 'in' ? 1.5 : 1 / 1.5);
    };
    box.addEventListener('wheel', (e) => {
      if (this.el.classList.contains('hidden') || this.el.offsetParent === null) return;
      e.preventDefault();
      this.zoomAt(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.clientX, e.clientY);
    }, { passive: false });
    // capture phase: a pan or pinch must win over painting and picking
    box.addEventListener('pointerdown', (e) => this.down(e), true);
    box.addEventListener('pointermove', (e) => this.move(e), true);
    for (const t of ['pointerup', 'pointercancel']) box.addEventListener(t, (e) => this.up(e), true);
  }

  get active() { return !!this.pan; }

  apply() {
    if (this.z <= 1.0001) { this.z = 1; this.tx = this.ty = 0; }
    this.el.style.transform = this.z === 1 ? '' : `translate(${this.tx}px, ${this.ty}px) scale(${this.z})`;
    this.bar.querySelector('.pct').textContent = `${Math.round(this.z * 100)}%`;
    this.box.classList.toggle('zoomed', this.z > 1);
    this.onChange?.();
  }

  reset() { this.z = 1; this.apply(); }

  /** Multiply the zoom by f, keeping the screen point (cx, cy) still (default: the centre). */
  zoomAt(f, cx, cy) {
    const r = this.el.getBoundingClientRect();
    cx ??= r.left + r.width / 2; cy ??= r.top + r.height / 2;
    const z2 = Math.min(this.max, Math.max(1, this.z * f));
    // layout centre of the untransformed element (scaling is about the centre)
    const c0x = r.left + r.width / 2 - this.tx, c0y = r.top + r.height / 2 - this.ty;
    const k = z2 / this.z;
    this.tx = cx - c0x - k * (cx - c0x - this.tx);
    this.ty = cy - c0y - k * (cy - c0y - this.ty);
    this.z = z2;
    this.apply();
  }

  down(e) {
    if (e.target.closest?.('.zoomBar')) return;
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const two = e.pointerType === 'touch' && this.pointers.size === 2;
    if (e.button === 1 || (e.button === 0 && spaceDown) || two) {
      e.preventDefault();
      e.stopPropagation();
      try { this.box.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ }
      this.pan = { pinch: two, ...this.gesture() };
      if (two) this.box.dispatchEvent(new CustomEvent('zoomgesture')); // lets painters cancel a stroke the first finger began
    }
  }

  gesture() {
    const pts = [...this.pointers.values()];
    const cx = pts.reduce((a, p) => a + p.x, 0) / pts.length, cy = pts.reduce((a, p) => a + p.y, 0) / pts.length;
    const d = pts.length > 1 ? Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) : 0;
    return { cx, cy, d };
  }

  move(e) {
    if (!this.pointers.has(e.pointerId)) return;
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (!this.pan) return;
    e.stopPropagation();
    const g = this.gesture();
    if (this.pan.pinch && this.pan.d && g.d) this.zoomAt(g.d / this.pan.d, g.cx, g.cy);
    if (this.z > 1) { this.tx += g.cx - this.pan.cx; this.ty += g.cy - this.pan.cy; this.apply(); }
    this.pan = { ...this.pan, ...g };
  }

  up(e) {
    this.pointers.delete(e.pointerId);
    if (!this.pan) return;
    e.stopPropagation();
    if (this.pan.pinch && this.pointers.size === 1) { this.pan = { pinch: false, ...this.gesture() }; return; }
    if (!this.pointers.size) this.pan = null;
  }
}
