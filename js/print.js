// Printing and cutting: page layout, outline tracing for cutting machines (SVG), and a
// minimal PDF writer (one page per sheet, same scale on every page, corner marks to line
// the sheets up). No libraries: the PDF holds one JPEG per page plus a few vector marks.

export const PAGE_SIZES = { // millimetres, portrait
  a4: [210, 297], a5: [148, 210], a3: [297, 420], letter: [215.9, 279.4], '5x7': [127, 177.8], '8x10': [203.2, 254],
};
const MARGIN = 12; // mm kept clear around the picture, room for the corner marks

/**
 * Where the picture goes on the page: as large as fits inside the margins, centred.
 * The page turns landscape when the picture is wider than tall.
 */
export function layout(size, W, H) {
  let [pw, ph] = PAGE_SIZES[size] ?? PAGE_SIZES.a4;
  if (W > H) [pw, ph] = [ph, pw];
  const k = Math.min((pw - 2 * MARGIN) / W, (ph - 2 * MARGIN) / H); // mm per pixel
  const w = W * k, h = H * k;
  return { pw, ph, x: (pw - w) / 2, y: (ph - h) / 2, w, h, mmPerPx: k };
}

// ───────────────────────── outline tracing ─────────────────────────
/**
 * Closed outlines of the opaque part of a sheet (alpha ≥ 128), holes included, in pixels.
 * Walks the cracks between inside and outside pixels (inside always on the right, so outer
 * edges run clockwise and holes anticlockwise), then smooths the pixel stair-steps and
 * thins the points.
 * @returns {number[][][]} loops of [x, y]
 */
export function traceOutlines(rgba, W, H, { minArea = 30, smooth = 2, tolerance = 0.8 } = {}) {
  const inside = (x, y) => x >= 0 && y >= 0 && x < W && y < H && rgba[(y * W + x) * 4 + 3] >= 128;
  const VW = W + 1;
  const next = new Map(); // vertex → list of next vertices
  const add = (x0, y0, x1, y1) => {
    const a = y0 * VW + x0, list = next.get(a);
    if (list) list.push(y1 * VW + x1); else next.set(a, [y1 * VW + x1]);
  };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (!inside(x, y)) continue;
    if (!inside(x, y - 1)) add(x, y, x + 1, y);         // top edge, left → right
    if (!inside(x + 1, y)) add(x + 1, y, x + 1, y + 1); // right edge, down
    if (!inside(x, y + 1)) add(x + 1, y + 1, x, y + 1); // bottom edge, right → left
    if (!inside(x - 1, y)) add(x, y + 1, x, y);         // left edge, up
  }
  const loops = [];
  for (const [start] of next) {
    while (next.get(start)?.length) {
      const loop = [];
      let v = start, prevDir = null;
      do {
        const list = next.get(v);
        let k = 0;
        if (list.length > 1 && prevDir) {
          // two ways on at a diagonal touch: turn right, so touching shapes stay separate
          const vx = v % VW, vy = (v / VW) | 0;
          let best = -Infinity;
          list.forEach((w, j) => {
            const dx = (w % VW) - vx, dy = ((w / VW) | 0) - vy;
            const turn = prevDir[0] * dy - prevDir[1] * dx; // cross product: > 0 is a right turn on screen
            if (turn > best) { best = turn; k = j; }
          });
        }
        const w = list.splice(k, 1)[0];
        if (!list.length) next.delete(v);
        const vx = v % VW, vy = (v / VW) | 0, wx = w % VW, wy = (w / VW) | 0;
        loop.push([vx, vy]);
        prevDir = [wx - vx, wy - vy];
        v = w;
      } while (v !== start && next.has(v));
      if (loop.length >= 4 && Math.abs(area(loop)) >= minArea) loops.push(simplify(smoothLoop(loop, smooth), tolerance));
    }
  }
  return loops;
}

function area(loop) {
  let a = 0;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) a += (loop[j][0] + loop[i][0]) * (loop[j][1] - loop[i][1]);
  return a / 2;
}

function smoothLoop(loop, passes) { // moving average on a closed loop: rounds off pixel steps
  let pts = loop;
  for (let s = 0; s < passes; s++) {
    const n = pts.length;
    pts = pts.map((p, i) => {
      const a = pts[(i - 1 + n) % n], b = pts[(i + 1) % n];
      return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4];
    });
  }
  return pts;
}

function simplify(pts, tol) { // Ramer–Douglas–Peucker on a closed loop
  if (pts.length < 8) return pts;
  // split at the point farthest from the first, so both halves are open chains
  let far = 0, fd = -1;
  pts.forEach((p, i) => { const d = (p[0] - pts[0][0]) ** 2 + (p[1] - pts[0][1]) ** 2; if (d > fd) { fd = d; far = i; } });
  const rdp = (a) => {
    if (a.length < 3) return a;
    const [x0, y0] = a[0], [x1, y1] = a[a.length - 1], dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy) || 1;
    let idx = 0, dmax = 0;
    for (let i = 1; i < a.length - 1; i++) {
      const d = Math.abs(dy * a[i][0] - dx * a[i][1] + x1 * y0 - y1 * x0) / L;
      if (d > dmax) { dmax = d; idx = i; }
    }
    if (dmax <= tol) return [a[0], a[a.length - 1]];
    const l = rdp(a.slice(0, idx + 1)), r = rdp(a.slice(idx));
    return l.slice(0, -1).concat(r);
  };
  const first = rdp(pts.slice(0, far + 1)), second = rdp(pts.slice(far).concat([pts[0]]));
  return first.slice(0, -1).concat(second.slice(0, -1));
}

// ───────────────────────── SVG ─────────────────────────
const f2 = (v) => +v.toFixed(2);

/** An SVG page (in mm) with the sheet's cut outline placed exactly where the PDF prints it. */
export function sheetSvg(loops, L, title) {
  const k = L.mmPerPx;
  const d = loops.map((loop) => 'M' + loop.map(([x, y]) => `${f2(L.x + x * k)},${f2(L.y + y * k)}`).join('L') + 'Z').join('');
  const esc = (t) => t.replace(/[<&>]/g, (c) => ({ '<': '&lt;', '&': '&amp;', '>': '&gt;' }[c]));
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${f2(L.pw)}mm" height="${f2(L.ph)}mm" viewBox="0 0 ${f2(L.pw)} ${f2(L.ph)}">
  <title>${esc(title)}</title>
  <!-- Cut line for this sheet, at print size. It lines up with the same page of the printable PDF. -->
  <path id="cut" d="${d}" fill="none" stroke="#ff0000" stroke-width="0.1" fill-rule="evenodd"/>
${cornerMarks(L).map(([x1, y1, x2, y2]) => `  <line class="mark" x1="${f2(x1)}" y1="${f2(y1)}" x2="${f2(x2)}" y2="${f2(y2)}" stroke="#000" stroke-width="0.2"/>`).join('\n')}
</svg>
`;
}

/** L-shaped marks just outside each corner of the picture: line sheets up by these. */
function cornerMarks(L) {
  const g = 2, len = 6, out = [];
  for (const [cx, sx] of [[L.x, -1], [L.x + L.w, 1]]) {
    for (const [cy, sy] of [[L.y, -1], [L.y + L.h, 1]]) {
      out.push([cx + sx * g, cy, cx + sx * (g + len), cy]); // horizontal arm
      out.push([cx, cy + sy * g, cx, cy + sy * (g + len)]); // vertical arm
    }
  }
  return out;
}

// ───────────────────────── PDF ─────────────────────────
/**
 * @param {{jpeg: Uint8Array, w: number, h: number, label: string}[]} pages back to front
 * @param {ReturnType<typeof layout>} L
 * @returns {Blob}
 */
export function makePdf(pages, L, docTitle) {
  const enc = new TextEncoder(), chunks = [], offsets = [];
  let pos = 0;
  const put = (x) => { const b = typeof x === 'string' ? enc.encode(x) : x; chunks.push(b); pos += b.length; };
  const pt = (mm) => (mm * 72 / 25.4).toFixed(2);
  const pdfText = (t) => '(' + t.replace(/[^\x20-\x7e]/g, '?').replace(/[\\()]/g, (c) => '\\' + c) + ')';
  const n = pages.length;
  // object numbers: 1 catalog, 2 pages, 3 font, 4 info, then per page: page, content, image
  const obj = (num, body) => { offsets[num] = pos; put(`${num} 0 obj\n`); body(); put('\nendobj\n'); };
  put('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n');
  const kids = pages.map((_, i) => `${5 + i * 3} 0 R`).join(' ');
  obj(1, () => put('<< /Type /Catalog /Pages 2 0 R >>'));
  obj(2, () => put(`<< /Type /Pages /Kids [${kids}] /Count ${n} >>`));
  obj(3, () => put('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'));
  obj(4, () => put(`<< /Title ${pdfText(docTitle)} /Creator (Diorama Slicer) >>`));
  const W = pt(L.pw), H = pt(L.ph);
  const yPdf = (mm) => L.ph - mm; // PDF's origin is bottom-left
  pages.forEach((pg, i) => {
    const pageNo = 5 + i * 3, contNo = pageNo + 1, imgNo = pageNo + 2;
    obj(pageNo, () => put(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${W} ${H}] /Resources << /Font << /F1 3 0 R >> /XObject << /Im ${imgNo} 0 R >> >> /Contents ${contNo} 0 R >>`));
    const marks = cornerMarks(L).map(([x1, y1, x2, y2]) => `${pt(x1)} ${pt(yPdf(y1))} m ${pt(x2)} ${pt(yPdf(y2))} l S`).join('\n');
    const content = [
      'q', `${pt(L.w)} 0 0 ${pt(L.h)} ${pt(L.x)} ${pt(yPdf(L.y + L.h))} cm`, '/Im Do', 'Q',
      '0 G 0.5 w', marks,
      'BT /F1 9 Tf 0.35 g', `${pt(L.x)} ${pt(yPdf(L.y + L.h) - 7)} Td`, `${pdfText(pg.label)} Tj`, 'ET',
    ].join('\n');
    obj(contNo, () => { const c = enc.encode(content); put(`<< /Length ${c.length} >>\nstream\n`); put(c); put('\nendstream'); });
    obj(imgNo, () => {
      put(`<< /Type /XObject /Subtype /Image /Width ${pg.w} /Height ${pg.h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${pg.jpeg.length} >>\nstream\n`);
      put(pg.jpeg); put('\nendstream');
    });
  });
  const xref = pos, count = 5 + n * 3;
  put(`xref\n0 ${count}\n0000000000 65535 f \n`);
  for (let k = 1; k < count; k++) put(`${String(offsets[k]).padStart(10, '0')} 00000 n \n`);
  put(`trailer\n<< /Size ${count} /Root 1 0 R /Info 4 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(chunks, { type: 'application/pdf' });
}

// ───────────────────────── Print Then Cut (Cricut / Silhouette) ─────────────────────────
// Cutting machines align their cuts with registration marks they print themselves, so they
// need plain images, not our PDF. Cricut's Print Then Cut area is 6.75 × 9.25 in.
export const PRINT_THEN_CUT = { w: 6.75, h: 9.25, dpi: 300, frameMm: 5 };

/** Size (px and inches) of the Print Then Cut image for a W×H picture, as large as fits. */
export function printThenCutSize(W, H) {
  let { w, h } = PRINT_THEN_CUT;
  if (W > H) [w, h] = [h, w];
  const k = Math.min(w / W, h / H); // inches per picture pixel
  const inW = W * k, inH = H * k;
  return { inW, inH, pxW: Math.round(inW * PRINT_THEN_CUT.dpi), pxH: Math.round(inH * PRINT_THEN_CUT.dpi) };
}

/** Add a pHYs chunk so programs that read it (Silhouette Studio, image editors) import at the right size. */
export function pngWithDpi(png, dpi, crc32) {
  const ppm = Math.round(dpi / 0.0254);
  const chunk = new Uint8Array(21), v = new DataView(chunk.buffer);
  v.setUint32(0, 9);
  chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
  v.setUint32(8, ppm); v.setUint32(12, ppm); chunk[16] = 1; // unit: metre
  v.setUint32(17, crc32(chunk.subarray(4, 17)));
  const at = 8 + 25; // after the signature and IHDR
  const out = new Uint8Array(png.length + chunk.length);
  out.set(png.subarray(0, at)); out.set(chunk, at); out.set(png.subarray(at), at + chunk.length);
  return out;
}
