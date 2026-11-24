// PLY download + parse + normals off the main thread (2026-11-22, user: "in scans the 3d viewport freezes at times":
// the parse + computeVertexNormals of a 400k-face model blocked the page ~1 s per load). Module workers don't see the
// page's import map: PLYLoader.worker.js imports three by path. The arrays go back transferred (no copy).
import { PLYLoader } from "/static/vendor/PLYLoader.worker.js";
self.onmessage = async (e) => {
  const { id, url } = e.data;
  try {
    const r = await fetch(url);
    if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
    const g = new PLYLoader().parse(await r.arrayBuffer()); g.computeVertexNormals();
    const out = { id, attrs: {}, index: g.index ? g.index.array : null }, tr = [];
    for (const [k, a] of Object.entries(g.attributes)) { out.attrs[k] = [a.array, a.itemSize, a.normalized]; tr.push(a.array.buffer); }
    if (out.index) tr.push(out.index.buffer);
    self.postMessage(out, tr);
  } catch (err) { self.postMessage({ id, error: String((err && err.message) || err) }); }
};
