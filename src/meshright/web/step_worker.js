// Writes a STEP file from the drawing steps the server worked out (cad_file.py).
// Runs apart from the page, so a slow part does not freeze it. The geometry is
// done by Open CASCADE (vendor/occt-wasm), which also checks the result.
import { OcctKernel } from './vendor/occt-wasm/index.js';

const AXES = { x: 0, y: 1, z: 2 };
const VIEW = { z: [0, 1], y: [0, 2], x: [1, 2] };
const REFUSED = 'This part could not be saved as a CAD file: its clean version does not make one solid '
  + 'piece. You can still save it as STL or 3MF.';

class Refused extends Error {}

function ring(loop) {
  if (loop.points) return loop.points;
  const [cx, cy, r] = loop.circle;
  return Array.from({ length: 96 }, (_, i) => {
    const turn = (2 * Math.PI * i) / 96;
    return [cx + r * Math.cos(turn), cy + r * Math.sin(turn)];
  });
}

function inside([x, y], outline) {
  let odd = false;
  outline.forEach((a, i) => {
    const b = outline[(i + 1) % outline.length];
    if (a[1] > y !== b[1] > y && a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]) > x) odd = !odd;
  });
  return odd;
}

// One closed outline pulled along an axis.
function pull(kernel, loop, { axis, from, to }) {
  const at = ([u, v]) => {
    const p = [0, 0, 0];
    p[VIEW[axis][0]] = u;
    p[VIEW[axis][1]] = v;
    p[AXES[axis]] = from;
    return { x: p[0], y: p[1], z: p[2] };
  };
  const along = [0, 0, 0];
  along[AXES[axis]] = 1;
  let edges;
  if (loop.circle) {
    const [cx, cy, r] = loop.circle;
    edges = [kernel.makeCircleEdge(at([cx, cy]), { x: along[0], y: along[1], z: along[2] }, r)];
  } else {
    const corners = loop.points.map(at);
    edges = corners.map((p, i) => kernel.makeLineEdge(p, corners[(i + 1) % corners.length]));
  }
  const face = kernel.makeFace(kernel.makeWire(edges));
  if (!kernel.isValid(face)) throw new Refused(REFUSED);
  return kernel.extrude(face, ...along.map((c) => c * (to - from)));
}

// Outlines inside outlines are holes, and outlines inside those are solid again.
function layer(kernel, step) {
  const rings = step.loops.map(ring);
  const depth = rings.map((r, i) => rings.filter((other, j) => j !== i && inside(r[0], other)).length);
  const order = depth.map((_, i) => i).sort((a, b) => depth[a] - depth[b] || a - b);
  let shape = null;
  for (const i of order) {
    const body = pull(kernel, step.loops[i], step);
    if (shape === null) shape = body;
    else shape = depth[i] % 2 === 0 ? kernel.fuse(shape, body) : kernel.cut(shape, body);
  }
  return shape;
}

function write(kernel, recipe) {
  let shape = null;
  for (const step of recipe.steps) {
    const body = layer(kernel, step);
    if (shape === null) shape = body;
    else shape = step.op === 'add' ? kernel.fuse(shape, body) : kernel.cut(shape, body);
  }
  shape = kernel.unifySameDomain(shape);
  const solids = kernel.getSubShapes(shape, 'solid');
  if (solids.length !== 1 || !kernel.isValid(shape)) throw new Refused(REFUSED);
  // The file must hold the same part the match was measured on.
  const off = Math.abs(kernel.getVolume(solids[0]) / recipe.volume - 1);
  if (!(off < 0.003)) throw new Refused(REFUSED);
  return kernel.exportStep(solids[0]);
}

self.onmessage = async ({ data: recipe }) => {
  try {
    const kernel = await OcctKernel.init();
    self.postMessage({ text: write(kernel, recipe) });
  } catch (err) {
    console.error(err);
    self.postMessage({ error: err instanceof Refused ? err.message : 'The CAD file could not be written. Your model is unchanged. You can still save it as STL or 3MF.' });
  }
};
