import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { STLLoader } from 'three/addons/STLLoader.js';
import { TransformControls } from 'three/addons/TransformControls.js';

const $ = (id) => document.getElementById(id);
const viewerEl = $('viewer');

// ---------------------------------------------------------------- 3D scene

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.localClippingEnabled = true;
renderer.setPixelRatio(window.devicePixelRatio);
viewerEl.prepend(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100000);
camera.position.set(200, 160, 200);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(1, 2, 1.5);
camera.add(sun);
scene.add(camera);

// Print files use Z-up; three.js uses Y-up. Everything model-related lives in
// modelRoot, which is rotated so the model's Z axis points up on screen.
// The model is shown where it really is: the grid is the print bed at Z = 0.
const modelRoot = new THREE.Group();
modelRoot.rotation.x = -Math.PI / 2;
scene.add(modelRoot);

let content = null;   // model + problem highlights, in the file's own coordinates
let grid = null;
let problemLines = null;
let homeView = null;
let lastSpan = null;
let currentGeometry = null;  // the model's triangles, in its own coordinates

const frontMaterial = new THREE.MeshStandardMaterial({
  color: 0x9fb4d0, roughness: 0.65, metalness: 0.05, flatShading: true,
  polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
});
// Rough spots view: colours per triangle (see applyRoughness).
const roughMaterial = new THREE.MeshStandardMaterial({
  vertexColors: true, roughness: 0.7, flatShading: true,
  polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
});
// What changed since the original file (see applyChanges).
const changeMaterial = new THREE.MeshStandardMaterial({
  vertexColors: true, roughness: 0.7, flatShading: true,
  polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
});
// The model's own colours (colour scans), drawn over the plain surface.
const colourMaterial = new THREE.MeshStandardMaterial({
  vertexColors: true, roughness: 0.75, flatShading: true,
  polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
});
// Back faces are drawn in a warning colour: seen through holes or on
// triangles that point the wrong way.
const backMaterial = new THREE.MeshStandardMaterial({
  color: 0xb85c5c, roughness: 0.9, flatShading: true, side: THREE.BackSide,
  polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
});

function resize() {
  const { clientWidth: w, clientHeight: h } = viewerEl;
  renderer.setSize(w, h, false);
  // The guided card covers the bottom of the view, and on a phone the tip sits
  // above it: centre the model in the space that is left.
  const cover = (el) => (el && el.offsetHeight ? Math.max(0, h - el.offsetTop) : 0);
  const cardCover = cover(guideCard);
  viewerEl.style.setProperty('--card-inset', `${cardCover}px`);
  const tipCover = window.innerWidth <= 760 ? cover(tipBox) : 0;
  const inset = Math.min(Math.max(cardCover, tipCover), h * 0.5);
  const free = Math.max(h - inset, 1);
  camera.aspect = w / free;
  camera.setViewOffset(Math.max(w, 1), free, 0, 0, Math.max(w, 1), Math.max(h, 1));  // also updates the projection
}
const guideCard = document.getElementById('card');
const tipBox = document.getElementById('tip');
const viewSizer = new ResizeObserver(resize);
for (const el of [viewerEl, guideCard, tipBox]) viewSizer.observe(el);
resize();

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  if (typeof placeMeasureLabel === 'function') placeMeasureLabel();
});

function clearModel() {
  if (content) {
    content.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
    modelRoot.remove(content);
  }
  if (grid) { scene.remove(grid); grid.geometry.dispose(); }
  content = grid = problemLines = null;
}

function meshFromGeometry(geometry) {
  const group = new THREE.Group();
  group.add(new THREE.Mesh(geometry, frontMaterial));
  group.add(new THREE.Mesh(geometry, backMaterial));
  return group;
}

function makeBedGrid(box, span) {
  // Print-bed style grid centred on the origin: 10 mm squares for typical
  // models, coarser for big ones, always wide enough to reach the model.
  const reach = Math.max(Math.abs(box.min.x), Math.abs(box.max.x), Math.abs(box.min.y), Math.abs(box.max.y));
  let cell = Math.pow(10, Math.max(0, Math.floor(Math.log10(span / 5))));
  let cells = Math.max(10, Math.ceil((reach * 2.4) / cell));
  while (cells > 400) { cell *= 10; cells = Math.max(10, Math.ceil((reach * 2.4) / cell)); }
  const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  const g = new THREE.GridHelper(cells * cell, cells, dark ? 0x4a5361 : 0x9aa1ab, dark ? 0x262c35 : 0xd3d7dc);
  g.material.transparent = true;
  g.material.opacity = 0.6;
  return g;
}

// keepView: after an edit, keep looking from the same direction instead of
// jumping back to the starting view.
function showModel(model, { keepView = false } = {}) {
  clearModel();
  content = new THREE.Group();
  content.add(model);
  modelRoot.add(content);
  currentGeometry = model.children[0].geometry;
  pickMarkers = null;

  const box = new THREE.Box3().setFromObject(model.children[0]);  // model coordinates, Z up
  const size = box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.y, size.z, 1e-6);
  grid = makeBedGrid(box, span);
  scene.add(grid);

  const worldBox = new THREE.Box3().setFromObject(content);
  const target = worldBox.getCenter(new THREE.Vector3());
  camera.near = span / 1000;
  camera.far = span * 100 + target.length() * 4;
  camera.updateProjectionMatrix();

  const homeOffset = new THREE.Vector3(1, 0.75, 1).normalize().multiplyScalar(span * 1.9);
  homeView = { target, position: target.clone().add(homeOffset) };

  if (keepView && lastSpan) {
    const offset = camera.position.clone().sub(controls.target).multiplyScalar(span / lastSpan);
    controls.target.copy(target);
    camera.position.copy(target.clone().add(offset));
    controls.update();
  } else {
    resetView();
  }
  lastSpan = span;
  cutRange = [worldBox.min.y - span * 0.01, worldBox.max.y + span * 0.01];
  applyWireframe();
  applyCut();
  if (typeof applyCoin === 'function') applyCoin();
  overhangShade = null;
  roughShade = null;
  colourShade = null;
  changeShade = null;
  if (typeof applyChanges === 'function') applyChanges();
  if (typeof applyOverhangs === 'function') applyOverhangs();
  if (typeof applyColours === 'function') applyColours();
  if (typeof applyRoughness === 'function') applyRoughness();
}

function resetView() {
  if (!homeView) return;
  controls.target.copy(homeView.target);
  // A tall, narrow view (a phone) needs the camera further back to fit the width.
  const back = 1 / Math.min(1, camera.aspect);
  camera.position.copy(homeView.position).sub(homeView.target).multiplyScalar(back).add(homeView.target);
  controls.update();
}

function addProblemLines(highlights) {
  if (!content) return;
  if (problemLines) content.remove(problemLines);
  problemLines = new THREE.Group();
  const layers = [
    [highlights.open_edges, 0xef4444],
    [highlights.non_manifold_edges, 0xf97316],
    [highlights.crossing_edges, 0xa855f7],
  ];
  for (const [coords, color] of layers) {
    if (!coords || coords.length === 0) continue;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(coords, 3));
    const lines = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    lines.renderOrder = 10;
    problemLines.add(lines);
  }
  problemLines.visible = $('toggle-problems').checked;
  content.add(problemLines);
}

// Cut view: hide everything above a horizontal plane. The inside shows in the
// dark "inside" colour, so walls, voids and hidden shells stand out.
const cutPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
let cutRange = [0, 1];

// On a sound model the inside only shows as a thin red fringe along sharp
// edges, which looks like damage. The red is kept for models with a fault and
// for the cut view.
let sound = false;
function tintInside() {
  const plain = sound && !$('toggle-cut').checked;
  backMaterial.color.set(plain ? frontMaterial.color : 0xb85c5c);
}

function applyCut() {
  const on = $('toggle-cut').checked && content;
  $('cut-height').hidden = !on;
  const planes = on ? [cutPlane] : [];
  frontMaterial.clippingPlanes = planes;
  backMaterial.clippingPlanes = planes;
  roughMaterial.clippingPlanes = planes;
  changeMaterial.clippingPlanes = planes;
  colourMaterial.clippingPlanes = planes;
  tintInside();
  if (on) {
    const share = Number($('cut-height').value) / 1000;
    cutPlane.constant = cutRange[0] + (cutRange[1] - cutRange[0]) * share;
  }
}

function applyWireframe() {
  const on = $('toggle-wireframe').checked;
  frontMaterial.wireframe = on;
  backMaterial.wireframe = on;
}

$('toggle-problems').addEventListener('change', (e) => {
  if (problemLines) problemLines.visible = e.target.checked;
});
$('toggle-wireframe').addEventListener('change', applyWireframe);
$('toggle-cut').addEventListener('change', applyCut);
$('cut-height').addEventListener('input', applyCut);
$('reset-view').addEventListener('click', resetView);

// ---------------------------------------------------------------- side panel

function showPanel(which) {
  for (const id of ['panel-empty', 'panel-busy', 'panel-error', 'panel-report']) {
    $(id).hidden = id !== which;
  }
}

function showError(message) {
  $('error-text').textContent = message;
  showPanel('panel-error');
  logError(message);
}

// The last things that went wrong, for "Report a problem" (never sent anywhere
// by itself).
const errorLog = [];
function logError(text) {
  errorLog.push({ at: new Date().toISOString(), text: String(text).slice(0, 500) });
  if (errorLog.length > 30) errorLog.shift();
}
window.addEventListener('error', (e) => logError(`${e.message} (${e.filename}:${e.lineno})`));

let statusTimer = null;
function showStatus(message, kind = 'info') {
  const el = $('status');
  el.textContent = message;
  el.className = kind;
  el.hidden = false;
  if (kind === 'error') logError(message);
  clearTimeout(statusTimer);
  // "busy" stays until the work finishes and the next message replaces it.
  if (kind !== 'busy') statusTimer = setTimeout(() => { el.hidden = true; }, kind === 'error' ? 8000 : 6000);
}

const fmt = (n, digits = 1) => Number(n).toLocaleString(undefined, { maximumFractionDigits: digits });

// Plain words for each quick fix the checker can offer, shown as a tooltip.
function fixTip(fix) {
  const tips = {
    place_on_bed: 'Sets the model flat on the bed and in the middle, the way it will print. Harmless any time.',
    cut_flat_bottom: 'Slices a thin layer off the bottom so it has a flat face to stand on',
    add_flat_base: 'Adds a thin flat plate under the model so it stands up',
    thicken: 'Gives a flat or paper-thin surface real thickness so it can be printed',
    split_to_fit: 'Cuts it into parts that each fit the bed, with pins so they glue back together lined up',
    reduce_detail: 'Simplifies the mesh so slicers load it quickly. Fine detail is kept where it matters.',
    remove_base: 'Cuts away the table or turntable the scanner picked up under the object',
    cleanup: 'Shows a plan of the fixes first. Nothing changes until you press Clean up in the plan.',
  };
  if (fix.action === 'scale') return /^Saved in/.test(fix.label) ? 'The file was saved in other units, so it came in the wrong size. This scales it to what it should be.' : 'Scales the model down until it fits the bed';
  return tips[fix.action] || '';
}

function renderIssues(issues) {
  const list = $('issues');
  list.replaceChildren();
  if (issues.length === 0) {
    const li = document.createElement('li');
    li.className = 'none';
    li.innerHTML = '<strong>No problems found</strong>';
    list.append(li);
  }
  for (const issue of issues) {
    const li = document.createElement('li');
    li.className = issue.severity;
    const title = document.createElement('strong');
    title.textContent = issue.title;
    const detail = document.createElement('p');
    detail.textContent = issue.detail;
    li.append(title, detail);
    // Cleanup has its own big button below the list, so only other fixes
    // (such as unit fixes or Put on bed) appear next to a problem.
    const quickFixes = (issue.fixes || []).filter((f) => !f.preview);
    if (quickFixes.length) {
      const fixes = document.createElement('div');
      fixes.className = 'fixes';
      for (const fix of quickFixes) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = fix.label;
        button.title = fixTip(fix);
        button.addEventListener('click', () => runAction(fix.action, fix.params));
        fixes.append(button);
      }
      li.append(fixes);
    }
    list.append(li);
  }
}

function renderStats(s) {
  const rows = [
    ['Size (mm)', s.size_mm.map((v) => fmt(v)).join(' × ')],
    ['Triangles', fmt(s.triangles, 0)],
    ['Separate pieces', fmt(s.pieces, 0)],
    ['Closed (watertight)', s.watertight ? 'Yes' : 'No'],
    ['Volume', s.volume_mm3 == null ? 'n/a (not closed)' : `${fmt(s.volume_mm3 / 1000, 2)} cm³`],
    ['Filament if solid', s.filament_g == null ? 'n/a (not closed)' : `up to ${fmt(s.filament_g, 0)} g ${s.material}`],
  ];
  const stats = $('stats');
  stats.replaceChildren();
  for (const [label, value] of rows) {
    const dt = document.createElement('dt');
    dt.textContent = label;
    const dd = document.createElement('dd');
    dd.textContent = value;
    stats.append(dt, dd);
  }
  ['x', 'y', 'z'].forEach((axis, i) => {
    const input = $(`size-${axis}`);
    if (document.activeElement !== input) input.value = Number(s.size_mm[i].toFixed(2));
  });
}

function renderHistory(history) {
  const list = $('history');
  list.replaceChildren();
  const first = document.createElement('li');
  first.textContent = 'Opened the file';
  first.className = history.position === 0 ? 'current' : '';
  if (history.dropped) first.textContent += ` (${history.dropped} older steps not kept)`;
  list.append(first);
  history.steps.forEach((step, i) => {
    const li = document.createElement('li');
    li.textContent = step.receipt;
    if (i + 1 === history.position) li.className = 'current';
    else if (i >= history.position) li.className = 'undone';
    list.append(li);
  });
  $('undo').disabled = !history.can_undo;
  $('redo').disabled = !history.can_redo;
  $('revert').disabled = history.position === 0;
}

function renderReport(state) {
  const ring = $('score-ring');
  ring.style.setProperty('--pct', state.score);
  ring.style.setProperty('--ring',
    state.score >= 90 && state.printable ? 'var(--good-ring)' : state.printable ? 'var(--warn-ring)' : 'var(--bad-ring)');
  $('score-value').textContent = state.score;
  $('verdict').textContent = state.verdict;
  $('file-name').textContent = state.name;
  renderIssues(state.issues);
  renderChecklist(state);
  renderStats(state.stats);
  renderHistory(state.history);
  showPanel('panel-report');
  lastState = state;
  for (const fn of stateListeners) fn(state);
}

// The guided card, the corner widgets and the report dialog (ui.js) follow
// the same state as the panel.
let lastState = null;
const stateListeners = [];

// ---------------------------------------------------------------- guided checklist

const FIX_CODES = new Set([
  'scan_table',
  'heavy_mesh', 'holes', 'non_manifold', 'self_intersections', 'inside_out', 'inconsistent_winding',
  'floating_debris', 'duplicate_faces', 'degenerate_faces', 'crossing_not_checked',
]);
const STAND_CODES = ['may_tip_over', 'small_contact', 'off_bed'];

function checklistRow(state, number, title, detail, button) {
  const li = document.createElement('li');
  li.className = state;
  const mark = document.createElement('span');
  mark.className = 'mark';
  mark.textContent = state === 'done' ? '✓' : state === 'todo' || state === 'blocked' ? '!' : String(number);
  const text = document.createElement('div');
  const strong = document.createElement('strong');
  strong.textContent = title;
  const small = document.createElement('small');
  small.textContent = detail;
  text.append(strong, small);
  li.append(mark, text);
  // One button, or several stacked (for example Shrink or Split).
  const buttons = (Array.isArray(button) ? button : [button]).filter(Boolean).map((spec) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = spec.primary ? 'primary' : '';
    b.textContent = spec.label;
    if (spec.title) b.title = spec.title;
    b.addEventListener('click', spec.run);
    return b;
  });
  if (buttons.length === 1) li.append(buttons[0]);
  else if (buttons.length) {
    const stack = document.createElement('div');
    stack.className = 'buttons';
    stack.append(...buttons);
    li.append(stack);
  }
  return li;
}

function renderChecklist(state) {
  const issues = new Map(state.issues.map((i) => [i.code, i]));
  const list = $('checklist');
  list.replaceChildren();

  // 1. Fix problems
  const toFix = state.issues.filter((i) => FIX_CODES.has(i.code));
  const fixBlocked = toFix.some((i) => i.severity === 'error');
  list.append(checklistRow(
    toFix.length ? (fixBlocked ? 'blocked' : 'todo') : 'done', 1, 'Fix problems',
    toFix.length ? `${toFix.length} thing${toFix.length === 1 ? '' : 's'} to fix` : 'No problems left',
    { label: 'Clean up…', run: openCleanup, title: 'Shows a plan of the fixes first. Nothing changes until you press Clean up in the plan.' },
  ));

  // 2. Stand it up
  const stand = STAND_CODES.map((c) => issues.get(c)).find(Boolean);
  const standFixes = (stand && stand.fixes) || [];
  list.append(checklistRow(
    stand ? 'todo' : 'done', 2, 'Stand it up',
    stand ? stand.title : 'Sits steadily on the bed',
    standFixes.length
      ? standFixes.map((fix) => ({ label: fix.label, run: () => runAction(fix.action, fix.params), title: fixTip(fix) }))
      : { label: 'Which way is up?', run: openUp, title: 'Tell MeshRight which side should touch the bed' },
  ));
  if (!stand) list.lastChild.classList.add('keep-button');

  // 3. Fits your printer
  const tooBig = issues.get('too_big');
  if (!printerChosen) {
    list.append(checklistRow('todo', 3, 'Fits your printer', 'Choose your printer to check', { label: 'Choose', run: openPrinter, title: 'Pick your printer so MeshRight can check the model fits the bed' }));
  } else if (tooBig) {
    // Shrink it, or split it into parts that each fit (keeps the full size).
    const buttons = tooBig.fixes.map((fix, i) => ({
      label: fix.label, primary: i === 0, run: () => runAction(fix.action, fix.params),
      title: fixTip(fix),
    }));
    list.append(checklistRow('blocked', 3, 'Fits your printer', `Too big for the ${printer.name}: shrink it, or split it into parts`, buttons));
  } else {
    list.append(checklistRow('done', 3, 'Fits your printer', `Fits the ${printer.name}`));
  }

  // 4. Export
  const ready = [...list.children].every((li) => li.classList.contains('done'));
  list.append(checklistRow(ready ? 'ready' : '', 4, 'Export for your slicer',
    ready ? 'Ready to print. Save it and open it in your slicer.' : 'You can export at any time',
    preferredSlicer()
      ? { label: `Open in ${preferredSlicer().name}`, primary: ready, run: () => sendToSlicer(preferredSlicer()), title: 'Saves a 3MF and opens it in the slicer straight away' }
      : { label: 'Export 3MF', primary: ready, run: () => exportAs('3mf'), title: 'Saves the model as a 3MF file for your slicer' }));
}

// ---------------------------------------------------------------- send to slicer

let slicers = [];

// The slicer made by the printer's maker when it is installed, otherwise
// OrcaSlicer (it knows most printers), otherwise any slicer found.
function preferredSlicer() {
  if (!slicers.length) return null;
  const brands = { bambu: /bambu/i, prusa: /prusa/i, creality: /creality/i };
  if (printerChosen && printer) {
    const match = slicers.find((s) => brands[s.id]?.test(printer.name));
    if (match) return match;
  }
  return slicers.find((s) => s.id === 'orca') || slicers[0];
}

async function sendToSlicer(slicer) {
  if (!docId || busy) return;
  $('export-menu').open = false;
  showStatus(`Opening in ${slicer.name}…`, 'busy');
  try {
    const result = await request(`api/doc/${docId}/send-to-slicer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ slicer: slicer.id }),
    });
    showStatus(result.message);
  } catch (err) {
    showStatus(err.message, 'error');
  }
}

async function loadSlicers() {
  try {
    slicers = await (await fetch('api/slicers')).json();
  } catch {
    slicers = [];
  }
  const holder = $('slicer-items');
  holder.replaceChildren();
  for (const slicer of slicers) {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('role', 'menuitem');
    button.append(`Open in ${slicer.name}`);
    const small = document.createElement('small');
    small.textContent = 'Saves a 3MF and opens it there';
    button.append(small);
    button.addEventListener('click', () => sendToSlicer(slicer));
    holder.append(button);
  }
  holder.hidden = slicers.length === 0;
}
loadSlicers();

// ---------------------------------------------------------------- printer

let printer = null;
let printerChosen = false;
let presets = [];
let materials = [];

function showPrinterName() {
  $('printer-name').textContent = printerChosen ? printer.name : 'Choose printer';
}

async function loadSettings() {
  try {
    const data = await request('api/settings');
    printer = data.printer;
    printerChosen = data.chosen;
    presets = data.presets;
    materials = data.materials;
    showPrinterName();
  } catch (err) {
    showStatus(err.message, 'error');
  }
}

function fillPrinterFields(p) {
  $('bed-x').value = p.bed_x;
  $('bed-y').value = p.bed_y;
  $('bed-z').value = p.bed_z;
  $('nozzle').value = p.nozzle_mm;
  $('material').value = p.material;
  $('clearance').value = p.clearance_mm ?? 0.3;
}

function openPrinter() {
  const select = $('printer-preset');
  select.replaceChildren();
  presets.forEach((p, i) => select.append(new Option(p.name, String(i))));
  select.append(new Option('Something else (enter the sizes)', 'other'));
  $('material').replaceChildren(...materials.map((m) => new Option(m, m)));
  const match = presets.findIndex((p) => printerChosen && p.name === printer.name);
  if (printerChosen) {
    select.value = match >= 0 ? String(match) : 'other';
    fillPrinterFields(printer);
  } else {
    select.value = '0';
    fillPrinterFields(presets[0]);
  }
  $('printer-error').hidden = true;
  $('printer-dialog').showModal();
}

$('printer-preset').addEventListener('change', (e) => {
  if (e.target.value !== 'other') fillPrinterFields(presets[Number(e.target.value)]);
});

$('printer-form').addEventListener('submit', async (e) => {
  if (e.submitter?.value !== 'save') return;
  e.preventDefault();
  const choice = $('printer-preset').value;
  const base = choice === 'other' ? { name: 'My printer', technology: 'filament' } : presets[Number(choice)];
  const material = $('material').value;
  const chosen = {
    ...base,
    bed_x: Number($('bed-x').value),
    bed_y: Number($('bed-y').value),
    bed_z: Number($('bed-z').value),
    nozzle_mm: Number($('nozzle').value),
    clearance_mm: Number($('clearance').value),
    material,
    technology: material === 'Resin' ? 'resin' : (base.technology === 'resin' ? 'filament' : base.technology),
  };
  try {
    const data = await request('api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ printer: chosen }),
    });
    printer = data.printer;
    printerChosen = data.chosen;
    showPrinterName();
    $('printer-dialog').close();
    showStatus(`Printer set to ${printer.name}`);
    if (docId) {
      const state = await request(`api/doc/${docId}/state`);
      renderReport(state);
      finishChecking(state);
    }
  } catch (err) {
    $('printer-error').textContent = err.message;
    $('printer-error').hidden = false;
  }
});

$('printer-open').addEventListener('click', openPrinter);
loadSettings();

// ---------------------------------------------------------------- talking to MeshRight

let docId = null;
let busy = false;

// The server's message for a failed request, as one plain sentence (a
// validation error arrives as a list of problems).
function errorText(data, status) {
  const detail = data && data.detail;
  if (typeof detail === 'string' && detail) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map((d) => (d && d.msg) || String(d)).join(' ');
  }
  return `Something went wrong (error ${status}).`;
}

async function request(url, options = {}) {
  let res;
  try {
    res = await fetch(url, options);
  } catch {
    throw new Error('Could not reach MeshRight. Is it still running?');
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(errorText(data, res.status));
    err.status = res.status;
    throw err;
  }
  return data;
}

// Download a file the server makes, reporting any error instead of a
// silent failure. Returns the response so callers can read its headers.
async function download(url, fallbackName) {
  let res;
  try {
    res = await fetch(url);
  } catch {
    throw new Error('Could not reach MeshRight. Is it still running?');
  }
  if (!res.ok) throw new Error(errorText(await res.json().catch(() => ({})), res.status));
  const blob = await res.blob();
  const header = res.headers.get('content-disposition') || '';
  const encoded = header.match(/filename\*=UTF-8''([^;]+)/i);
  const plain = header.match(/filename="([^"]+)"/);
  let name = fallbackName;
  try { name = encoded ? decodeURIComponent(encoded[1]) : plain ? plain[1] : fallbackName; } catch { /* keep fallback */ }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  return res;
}

// Anything that slips through still reaches the user as a message.
window.addEventListener('unhandledrejection', (event) => {
  const message = event.reason && event.reason.message;
  showStatus(message || 'Something went wrong. Please try again.', 'error');
});

// The server reads every supported format, fixes units and orientation, and
// sends back the exact mesh it checked, so the highlights always line up.
async function fetchModel(id) {
  const res = await fetch(`api/doc/${id}/mesh`);
  if (!res.ok) throw new Error('Could not load the model for display.');
  const shown = Number(res.headers.get('X-Shown-Triangles'));
  const total = Number(res.headers.get('X-Total-Triangles'));
  const note = $('display-note');
  note.hidden = !(shown && total && shown < total);
  if (!note.hidden) {
    note.textContent = `Showing a lighter copy for speed (${fmt(shown, 0)} of ${fmt(total, 0)} triangles). Fixes and export use full detail.`;
  }
  return meshFromGeometry(new STLLoader().parse(await res.arrayBuffer()));
}

// Upload with a progress bar: big scans can take a while.
let currentUpload = null;  // the file being opened, so Cancel can stop it

function uploadWithProgress(url, body, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    currentUpload = xhr;
    xhr.open('POST', url);
    xhr.addEventListener('abort', () => {
      const err = new Error('Cancelled');
      err.cancelled = true;
      reject(err);
    });
    xhr.addEventListener('loadend', () => { if (currentUpload === xhr) currentUpload = null; });
    xhr.upload.addEventListener('progress', (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); });
    xhr.upload.addEventListener('load', () => onProgress(1));
    xhr.addEventListener('load', () => {
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(new Error(errorText(data, xhr.status)));
    });
    xhr.addEventListener('error', () => reject(new Error('Could not reach MeshRight. Is it still running?')));
    xhr.send(body);
  });
}

let colourShade = null;
let colouredDoc = null;  // the model whose Colours switch was last set

async function showState(state, { keepView }) {
  const model = await fetchModel(state.doc_id);
  // A model with colours shows them, switched on the first time it is seen.
  $('colour-toggle').hidden = !state.has_colour;
  $('export-colours').hidden = !state.has_colour;
  if (state.has_colour && colouredDoc !== state.doc_id) $('toggle-colour').checked = true;
  if (state.has_colour) colouredDoc = state.doc_id;
  if (!state.has_colour) $('toggle-colour').checked = false;
  sound = state.stats?.volume_mm3 != null && !(state.issues || []).some((i) => i.code === 'inside_out');
  showModel(model, { keepView });
  tintInside();
  addProblemLines(state.highlights);
  renderReport(state);
  finishChecking(state);
}

// A big scan is shown before its slowest check is done. Ask for the full
// result and put it in the panel, unless the model has changed meanwhile.
let checkNumber = 0;
async function finishChecking(state) {
  const mine = ++checkNumber;
  if (!state.checking) return;
  try {
    const full = await request(`api/doc/${state.doc_id}/state?full=true`);
    // A step that is running may still be cancelled, so wait for how it ends.
    while (busy && mine === checkNumber) await new Promise((done) => { setTimeout(done, 300); });
    if (mine !== checkNumber || docId !== state.doc_id || full.checking) return;
    addProblemLines(full.highlights);
    renderReport(full);
  } catch (_) { /* the model may be closed; the panel already says what is not checked */ }
}

function setBusy(on) {
  busy = on;
  document.body.classList.toggle('busy', on);
}

// Every change goes through here: an action, or undo / redo / revert.
// Leave any clicking mode (picking the bottom, erasing, merging): their
// clicks belong to the model as it was.
function exitModes({ keepBrush = false } = {}) {
  if (sculpting && !keepBrush) stopSculpt();
  if (cutter) stopCutter();
  if (measuring) stopMeasure();
  if (holing) stopHole();
  stopPick();
  stopPiece();
  stopHoles();
  if (!lassoLayer.hidden) stopErase();
  if (mergeScan) stopMerge();
  if (combineScan) stopCombine();
  stopSpots();
  $('tip').hidden = true;
}

// While a step runs, ask the server every half second how far it has got,
// and offer Cancel. Only shown once a step has run for over a second, so
// quick steps do not flash it.
let progressTimer = null;
function startProgress(forDoc) {
  stopProgress();
  const started = performance.now();
  const box = $('progress');
  $('progress-cancel').disabled = false;
  $('progress-cancel').textContent = 'Cancel';
  const tick = async () => {
    const seconds = (performance.now() - started) / 1000;
    if (seconds > 1) box.hidden = false;
    $('progress-time').textContent = `${Math.floor(seconds)} s`;
    try {
      const job = await request(`api/doc/${forDoc}/progress`);
      if (!progressTimer) return;
      if (job.busy) {
        $('progress-text').textContent = job.cancelling ? 'Stopping…' : (job.note || job.title || 'Working…');
        const bar = $('progress-bar');
        bar.classList.toggle('unknown', job.fraction == null);
        bar.style.width = job.fraction == null ? '' : `${Math.max(4, job.fraction * 100)}%`;
      }
    } catch (_) { /* the bar is a nicety: the step itself reports errors */ }
  };
  progressTimer = setInterval(tick, 500);
  tick();
}
function stopProgress() {
  clearInterval(progressTimer);
  progressTimer = null;
  $('progress').hidden = true;
  $('progress-bar').style.width = '';
}
$('progress-cancel').addEventListener('click', async () => {
  if (!docId) return;
  $('progress-cancel').disabled = true;
  $('progress-cancel').textContent = 'Stopping…';
  try { await request(`api/doc/${docId}/cancel`, { method: 'POST' }); } catch (_) { /* finishes anyway */ }
});

async function change(path, body, receipt, busyText) {
  if (!docId || busy) return;
  const forDoc = docId;
  // The brush does not depend on the shape, so it stays on between strokes
  // and through undo.
  exitModes({ keepBrush: true });
  hideCompare();
  setBusy(true);
  if (busyText) showStatus(busyText, 'busy');
  if (path === 'action') startProgress(forDoc);
  try {
    const state = await request(`api/doc/${docId}/${path}`, {
      method: 'POST',
      headers: body ? { 'Content-Type': 'application/json' } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    if (forDoc !== docId) return;  // another file was opened meanwhile
    await showState(state, { keepView: true });
    const text = receipt ? receipt(state) : null;
    if (text) showStatus(text);
    return true;
  } catch (err) {
    // A cancel is what the user asked for, so it is news, not an error.
    showStatus(err.message, err.status === 409 ? 'info' : 'error');
    return false;
  } finally {
    if (path === 'action') stopProgress();
    setBusy(false);
  }
}

const BUSY_TEXT = {
  make_printable: 'Making it printable…',
  cleanup: 'Cleaning up…',
  make_solid: 'Rebuilding as a solid…',
  merge_scan: 'Lining up and fusing the scans…',
  join_piece: 'Joining the piece on…',
  scan_to_print: 'Cleaning up the scan…',
  remove_base: 'Removing the scan table…',
  smooth_scan: 'Smoothing…',
  remove_spikes: 'Looking for spikes…',
  remesh: 'Evening out the triangles. A big model can take a minute…',
  fill_picked: 'Filling the holes…',
  repair_wound: 'Repairing the wound…',
  symmetry_repair: 'Rebuilding the damaged side…',
  photo_repair: 'Matching the photo to the model…',
  seam_polish: 'Polishing the seam…',
  extend_break: 'Rebuilding the broken end…',
  curvature_map: 'Colouring by shape…',
  deviation_map: 'Measuring how far the repair moved the surface…',
  analyse_mold: 'Checking the part for a mold…',
  make_mold: 'Building the mold. This can take a minute…',
  prepare_for_cad: 'Getting the model ready for CAD…',
  measure_for_cad: 'Measuring flat faces and round holes…',
  check_for_cad: 'Checking whether this can become a CAD part…',
  rebuild_for_cad: 'Rebuilding it as a clean part…',
  combine_models: 'Combining…',
  cut_in_two: 'Cutting…',
  hollow: 'Hollowing…',
  make_bust: 'Making the bust…',
  split_to_fit: 'Splitting into parts…',
};

function runAction(action, params = {}) {
  return change('action', { action, params }, (state) => {
    const steps = state.history.steps;
    return steps.length ? steps[state.history.position - 1]?.receipt : null;
  }, BUSY_TEXT[action]);
}

// The one big button: every repair in one go, undone in one go.
// Only a person can tell a table from a wide brim, so that is the one question.
async function makePrintable() {
  if (!docId || busy) return undefined;
  const forDoc = docId;
  if (!(lastState?.issues || []).some((i) => i.code === 'scan_table')) return runAction('make_printable');
  const ask = $('table-dialog');
  if (ask.open) return undefined;
  ask.returnValue = '';
  // The second half of a double click must not answer the question.
  const opened = performance.now();
  const early = (e) => { if (e.detail && performance.now() - opened < 500) { e.preventDefault(); e.stopPropagation(); } };
  ask.addEventListener('click', early, true);
  ask.addEventListener('close', () => ask.removeEventListener('click', early, true), { once: true });
  ask.showModal();
  await new Promise((closed) => { ask.addEventListener('close', closed, { once: true }); });
  if (docId !== forDoc || !['table', 'keep'].includes(ask.returnValue)) return undefined;
  return runAction('make_printable', { keep_flat: ask.returnValue === 'keep' });
}

// ---------------------------------------------------------------- which way is up

const thumbMaterials = [
  new THREE.MeshStandardMaterial({ color: 0x9fb4d0, roughness: 0.65, metalness: 0.05, flatShading: true }),
  new THREE.MeshStandardMaterial({ color: 0xb85c5c, roughness: 0.9, flatShading: true, side: THREE.BackSide }),
];
let thumbRenderer = null;

// A small picture of the model resting with `down` pointing at the bed.
function renderThumb(down, { wire = false } = {}) {
  const w = 240;
  const h = 180;
  if (!thumbRenderer) {
    thumbRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    thumbRenderer.setPixelRatio(1);
    thumbRenderer.setSize(w, h);
  }
  const thumbScene = new THREE.Scene();
  thumbScene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6));
  const cam = new THREE.PerspectiveCamera(35, w / h, 0.1, 1e7);
  const light = new THREE.DirectionalLight(0xffffff, 1.4);
  light.position.set(1, 2, 1.5);
  cam.add(light);
  thumbScene.add(cam);

  const root = new THREE.Group();
  root.rotation.x = -Math.PI / 2;
  thumbScene.add(root);
  const turned = new THREE.Group();
  turned.quaternion.setFromUnitVectors(new THREE.Vector3(...down).normalize(), new THREE.Vector3(0, 0, -1));
  for (const material of thumbMaterials) turned.add(new THREE.Mesh(currentGeometry, material));
  let lines = null;
  if (wire) {
    // The triangle edges, so the picture shows how fine the surface is.
    lines = new THREE.WireframeGeometry(currentGeometry);
    turned.add(new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: 0x1d2a3d, transparent: true, opacity: 0.45 })));
  }
  const holder = new THREE.Group();
  holder.add(turned);
  const box = new THREE.Box3().setFromObject(turned);
  const size = box.getSize(new THREE.Vector3());
  const centre = box.getCenter(new THREE.Vector3());
  holder.position.set(-centre.x, -centre.y, -box.min.z);
  root.add(holder);

  const span = Math.max(size.x, size.y, size.z, 1e-6);
  const bed = new THREE.Mesh(
    new THREE.CircleGeometry(span * 0.9, 48),
    new THREE.MeshBasicMaterial({ color: 0x8894a8, transparent: true, opacity: 0.18 }),
  );
  bed.rotation.x = -Math.PI / 2;
  thumbScene.add(bed);

  const target = new THREE.Vector3(0, size.z / 2, 0);
  cam.position.copy(target).add(new THREE.Vector3(1, 0.7, 1).normalize().multiplyScalar(span * 2.1));
  cam.near = span / 1000;
  cam.far = span * 100;
  cam.lookAt(target);
  cam.updateProjectionMatrix();
  thumbRenderer.render(thumbScene, cam);
  bed.geometry.dispose();
  lines?.dispose();
  return thumbRenderer.domElement.toDataURL('image/png');
}

let upChoices = [];

async function openUp() {
  if (!docId || busy) return;
  const dialog = $('up-dialog');
  $('up-choices').replaceChildren();
  $('up-intro').textContent = 'Finding likely bottoms…';
  dialog.showModal();
  try {
    upChoices = await request(`api/doc/${docId}/up-candidates`);
  } catch (err) {
    $('up-intro').textContent = err.message;
    return;
  }
  $('up-intro').textContent = 'Pick the picture that shows the model standing the right way up.';
  upChoices.forEach((choice, i) => {
    const button = document.createElement('button');
    button.type = 'submit';
    button.value = String(i);
    const img = document.createElement('img');
    img.alt = '';
    img.src = renderThumb(choice.down);
    const title = document.createElement('strong');
    title.textContent = i === 0 ? 'Best guess' : `Option ${i + 1}`;
    button.append(img, title, document.createTextNode(choice.reason));
    $('up-choices').append(button);
  });
}

$('up-open').addEventListener('click', openUp);
$('up-dialog').addEventListener('close', () => {
  const choice = $('up-dialog').returnValue;
  $('up-dialog').returnValue = '';
  if (choice === 'pick') startPick();
  else if (/^\d+$/.test(choice) && upChoices[Number(choice)]) {
    const [x, y, z] = upChoices[Number(choice)].down;
    runAction('set_bottom', { down_x: x, down_y: y, down_z: z });
  }
});

// Pick the bottom: click points on the model, then lay it flat on them.
let picking = false;
let pickPoints = [];
let pickMarkers = null;
const raycaster = new THREE.Raycaster();
let pointerStart = null;

function updatePickBar() {
  const n = pickPoints.length;
  $('pick-text').textContent = n < 3
    ? `Click ${3 - n} more point${3 - n === 1 ? '' : 's'} that should touch the bed`
    : `${n} points picked. More points even out scan bumps.`;
  $('pick-done').disabled = n < 3;
  $('pick-undo').disabled = n === 0;
}

function startPick() {
  if (!docId || !content) return;
  exitModes();
  picking = true;
  pickPoints = [];
  $('status').hidden = true;
  document.body.classList.add('picking');
  $('pick-bar').hidden = false;
  updatePickBar();
}

function stopPick() {
  picking = false;
  document.body.classList.remove('picking');
  $('pick-bar').hidden = true;
  if (pickMarkers && content) content.remove(pickMarkers);
  pickMarkers = null;
  pickPoints = [];
}

function addPickMarker(point) {
  if (!pickMarkers) {
    pickMarkers = new THREE.Group();
    content.add(pickMarkers);
  }
  const radius = (lastSpan || 10) * 0.01;
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0x0071e3, depthTest: false }),
  );
  marker.renderOrder = 20;
  marker.position.copy(point);
  pickMarkers.add(marker);
}

renderer.domElement.addEventListener('pointerdown', (e) => { pointerStart = [e.clientX, e.clientY]; });
let pieceMode = false;

function startPiece() {
  if (!docId || !content || busy) return;
  exitModes();
  pieceMode = true;
  document.body.classList.add('picking');
  $('piece-bar').hidden = false;
  $('status').hidden = true;
}

function stopPiece() {
  pieceMode = false;
  document.body.classList.remove('picking');
  $('piece-bar').hidden = true;
}

// Where on the model (in its own coordinates) a click landed, or null.
function modelPointAt(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObject(content.children[0], true)[0];
  return hit ? content.worldToLocal(hit.point.clone()) : null;
}

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!pieceMode || !pointerStart || !content) return;
  if (Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]) > 5) return;
  const point = modelPointAt(e);
  if (!point) return;
  stopPiece();
  runAction('erase_piece', { point: point.toArray() });
});

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!picking || !pointerStart || !content) return;
  const moved = Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]);
  if (moved > 5) return;  // that was a drag to turn the view
  const local = modelPointAt(e);
  if (!local) return;
  pickPoints.push([local.x, local.y, local.z]);
  addPickMarker(local);
  updatePickBar();
});

$('pick-start').addEventListener('click', startPick);
$('thick-open').addEventListener('click', () => { if (docId && !busy) $('thick-dialog').showModal(); });
$('thick-dialog').addEventListener('close', () => {
  const choice = $('thick-dialog').returnValue;
  $('thick-dialog').returnValue = '';
  if (choice === 'apply') runAction('thicken', { thickness_mm: Number($('thickness').value) });
});
$('solid-open').addEventListener('click', () => {
  if (!docId || busy) return;
  openCleanup();
});
$('piece-start').addEventListener('click', startPiece);
$('piece-cancel').addEventListener('click', stopPiece);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && pieceMode) stopPiece(); });
$('pick-cancel').addEventListener('click', stopPick);
$('pick-undo').addEventListener('click', () => {
  pickPoints.pop();
  if (pickMarkers && pickMarkers.children.length) pickMarkers.remove(pickMarkers.children.at(-1));
  updatePickBar();
});
$('pick-done').addEventListener('click', () => {
  const points = pickPoints.slice();
  stopPick();
  runAction('lay_flat', { points });
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && picking) stopPick(); });

// ---------------------------------------------------------------- fill holes

// Every hole gets a ring on the model: amber will be filled, blue stays open.
// A click on a hole, or inside it, switches it.
let holeRings = null;  // { group, holes: [{ at, width_mm, fill, segments, mesh }] }
const HOLE_FILL = new THREE.MeshBasicMaterial({ color: 0xf59e0b, depthTest: false, transparent: true });
const HOLE_KEEP = new THREE.MeshBasicMaterial({ color: 0x38bdf8, depthTest: false, transparent: true, opacity: 0.85 });
const RINGS_DRAWN = 300;  // the widest ones; smaller holes are only counted

let holesAsked = 0;  // only the latest press of Fill holes counts
async function startHoles() {
  if (!docId || !content || busy) return;
  exitModes();
  const forDoc = docId;
  holesAsked += 1;
  const asked = holesAsked;
  let found;
  try {
    found = (await request(`api/doc/${docId}/hole-rims`)).holes;
  } catch (err) {
    if (asked === holesAsked) showStatus(err.message, 'error');
    return;
  }
  if (asked !== holesAsked || forDoc !== docId || !content || busy) return;
  exitModes();  // another tool may have been opened while this loaded
  if (!found.length) {
    showStatus('This model has no holes to fill.');
    return;
  }
  const group = new THREE.Group();
  const size = new THREE.Box3().setFromObject(content).getSize(new THREE.Vector3()).length() / 2 || 50;
  const rod = new THREE.CylinderGeometry(1, 1, 1, 6);
  const up = new THREE.Vector3(0, 1, 0);
  const holes = found.map((hole, n) => {
    const p = hole.rim;
    const segments = [];
    for (let i = 0; i < p.length; i += 6) segments.push([new THREE.Vector3(p[i], p[i + 1], p[i + 2]), new THREE.Vector3(p[i + 3], p[i + 4], p[i + 5])]);
    let mesh = null;
    if (n < RINGS_DRAWN) {
      mesh = new THREE.InstancedMesh(rod, HOLE_FILL, segments.length);
      const thick = Math.min(size * 0.006, Math.max(hole.width_mm * 0.05, size * 0.002));
      const place = new THREE.Matrix4();
      segments.forEach(([a, b], k) => {
        const along = b.clone().sub(a);
        const length = along.length() || 1e-6;
        const turn = new THREE.Quaternion().setFromUnitVectors(up, along.divideScalar(length));
        place.compose(a.clone().add(b).multiplyScalar(0.5), turn, new THREE.Vector3(thick, length, thick));
        mesh.setMatrixAt(k, place);
      });
      mesh.renderOrder = 12;
      group.add(mesh);
    }
    return { at: hole.at, width: hole.width_mm, fill: !hole.keep, segments, mesh };
  });
  // Nothing but openings that look meant: whoever opens this wants them filled.
  if (!holes.some((h) => h.fill)) holes.forEach((h) => { h.fill = true; });
  holeRings = { group, holes, rod };
  content.add(group);
  document.body.classList.add('picking');
  document.body.classList.remove('drawer-open');  // the tools would cover the model
  $('holes-bar').hidden = false;
  $('status').hidden = true;
  showHoles();
}

function showHoles() {
  const { holes } = holeRings;
  for (const h of holes) if (h.mesh) h.mesh.material = h.fill ? HOLE_FILL : HOLE_KEEP;
  const n = holes.filter((h) => h.fill).length;
  $('holes-text').textContent = holes.length === 1
    ? (n ? '1 hole' : 'The hole stays open')
    : `${n} of ${holes.length} will be filled. Click a hole to change it.`;
  $('holes-do').textContent = n === 1 ? 'Fill 1 hole' : `Fill ${n} holes`;
  $('holes-do').disabled = n === 0;
  $('holes-all').hidden = n === holes.length;
}

function stopHoles() {
  if (!holeRings) return;
  holeRings.group.removeFromParent();
  for (const h of holeRings.holes) h.mesh?.dispose();
  holeRings.rod.dispose();
  holeRings = null;
  document.body.classList.remove('picking');
  $('holes-bar').hidden = true;
}

// The hole under a click: the smallest ring round it, or else the nearest rim.
function holeAt(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top;
  const flat = (v) => {
    const p = content.localToWorld(v.clone()).project(camera);
    return [(p.x + 1) / 2 * rect.width, (1 - p.y) / 2 * rect.height];
  };
  let around = null, smallest = Infinity, beside = null, nearest = 14;
  for (const h of holeRings.holes) {
    if (!h.mesh) continue;
    let inside = false, near = Infinity, x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [a, b] of h.segments) {
      const [ax, ay] = flat(a), [bx, by] = flat(b);
      if ((ay > y) !== (by > y) && x < ax + (y - ay) * (bx - ax) / (by - ay)) inside = !inside;
      const long = (bx - ax) ** 2 + (by - ay) ** 2;
      const t = long ? Math.min(1, Math.max(0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / long)) : 0;
      near = Math.min(near, Math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y));
      x0 = Math.min(x0, ax); x1 = Math.max(x1, ax); y0 = Math.min(y0, ay); y1 = Math.max(y1, ay);
    }
    const area = (x1 - x0) * (y1 - y0);
    if (inside && area < smallest) { smallest = area; around = h; }
    if (near < nearest) { nearest = near; beside = h; }
  }
  return beside || around;
}

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!holeRings || !pointerStart || !content) return;
  if (Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]) > 5) return;
  const hole = holeAt(e);
  if (!hole) return;
  hole.fill = !hole.fill;
  showHoles();
});
$('holes-open').addEventListener('click', startHoles);
$('print-card').addEventListener('click', () => { if (docId && !busy) makePrintable(); });
$('step-card').addEventListener('click', () => $('export-step').click());
$('holes-all').addEventListener('click', () => { holeRings.holes.forEach((h) => { h.fill = true; }); showHoles(); });
$('holes-cancel').addEventListener('click', stopHoles);
$('holes-do').addEventListener('click', () => {
  const points = holeRings.holes.filter((h) => h.fill).map((h) => h.at);
  stopHoles();
  runAction('fill_picked', { points });
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { holesAsked += 1; stopHoles(); } });

// ---------------------------------------------------------------- erase an area

const lassoLayer = $('lasso-layer');
let lasso = [];          // screen points of the loop being drawn, in CSS pixels
let lassoNdc = null;     // the finished loop in -1..1 screen coordinates
let erasePreview = null; // red overlay of the triangles that would go
let drawing = false;
let lassoPurpose = 'erase';  // 'erase', or 'part' (Make a part)
const LASSO_TEXT = {
  erase: { draw: 'Draw a loop around what you want to erase', ready: 'The red area will be erased', button: 'Erase', colour: 0xff3b30, css: '#ff3b30', fill: 'rgba(255, 59, 48, 0.08)' },
  part: { draw: 'Draw a loop round the area the new part should cover', ready: 'The blue area is where the part goes. Press Make part… to carry on', button: 'Make part…', colour: 0x0071e3, css: '#0071e3', fill: 'rgba(0, 113, 227, 0.08)' },
};

function viewMatrix() {
  camera.updateMatrixWorld();
  content.updateMatrixWorld();
  return new THREE.Matrix4()
    .multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
    .multiply(content.matrixWorld);
}

function startErase(purpose = 'erase') {
  if (!docId || !content || busy) return;
  exitModes();
  lassoPurpose = purpose === 'part' ? 'part' : 'erase';
  $('erase-do').textContent = LASSO_TEXT[lassoPurpose].button;
  $('erase-do').classList.toggle('danger', lassoPurpose === 'erase');
  controls.enabled = false;
  lassoLayer.hidden = false;
  const rect = viewerEl.getBoundingClientRect();
  lassoLayer.width = rect.width * devicePixelRatio;
  lassoLayer.height = rect.height * devicePixelRatio;
  $('erase-bar').hidden = false;
  $('status').hidden = true;
  resetLasso();
}

function resetLasso() {
  lasso = [];
  lassoNdc = null;
  clearErasePreview();
  lassoLayer.getContext('2d').clearRect(0, 0, lassoLayer.width, lassoLayer.height);
  $('erase-text').textContent = LASSO_TEXT[lassoPurpose].draw;
  $('erase-do').hidden = true;
  $('erase-again').hidden = true;
  lassoLayer.style.pointerEvents = 'auto';
}

function stopErase() {
  controls.enabled = true;
  lassoLayer.hidden = true;
  $('erase-bar').hidden = true;
  clearErasePreview();
  lasso = [];
  lassoNdc = null;
}

function clearErasePreview() {
  if (erasePreview) {
    erasePreview.geometry.dispose();
    erasePreview.parent?.remove(erasePreview);
    erasePreview = null;
  }
}

function drawLasso(closed) {
  const ctx = lassoLayer.getContext('2d');
  ctx.clearRect(0, 0, lassoLayer.width, lassoLayer.height);
  if (lasso.length < 2) return;
  ctx.save();
  ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.beginPath();
  ctx.moveTo(lasso[0][0], lasso[0][1]);
  for (const [x, y] of lasso.slice(1)) ctx.lineTo(x, y);
  if (closed) ctx.closePath();
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = LASSO_TEXT[lassoPurpose].css;
  ctx.fillStyle = LASSO_TEXT[lassoPurpose].fill;
  if (closed) ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function insideLoop(x, y, loop) {
  let inside = false;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const [xi, yi] = loop[i];
    const [xj, yj] = loop[j];
    if ((yi > y) !== (yj > y) && x < xi + ((y - yi) * (xj - xi)) / (yj - yi)) inside = !inside;
  }
  return inside;
}

// Show in red which triangles the loop would erase (on the displayed copy).
function previewErase() {
  clearErasePreview();
  const positions = currentGeometry.getAttribute('position').array;
  const m = viewMatrix().elements;
  const eye = content.worldToLocal(camera.position.clone());
  const facingOnly = $('erase-facing').checked;
  const picked = [];
  for (let i = 0; i < positions.length; i += 9) {
    const cx = (positions[i] + positions[i + 3] + positions[i + 6]) / 3;
    const cy = (positions[i + 1] + positions[i + 4] + positions[i + 7]) / 3;
    const cz = (positions[i + 2] + positions[i + 5] + positions[i + 8]) / 3;
    const w = m[3] * cx + m[7] * cy + m[11] * cz + m[15];
    if (w <= 1e-9) continue;
    const sx = (m[0] * cx + m[4] * cy + m[8] * cz + m[12]) / w;
    const sy = (m[1] * cx + m[5] * cy + m[9] * cz + m[13]) / w;
    if (!insideLoop(sx, sy, lassoNdc)) continue;
    if (facingOnly) {
      const ux = positions[i + 3] - positions[i], uy = positions[i + 4] - positions[i + 1], uz = positions[i + 5] - positions[i + 2];
      const vx = positions[i + 6] - positions[i], vy = positions[i + 7] - positions[i + 1], vz = positions[i + 8] - positions[i + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (nx * (eye.x - cx) + ny * (eye.y - cy) + nz * (eye.z - cz) <= 0) continue;
    }
    for (let k = 0; k < 9; k++) picked.push(positions[i + k]);
  }
  const count = picked.length / 9;
  if (!count) {
    $('erase-text').textContent = 'Nothing inside that loop. Draw it around part of the model.';
    $('erase-again').hidden = false;
    return;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(picked, 3));
  erasePreview = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    color: LASSO_TEXT[lassoPurpose].colour, transparent: true, opacity: 0.55, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  }));
  erasePreview.renderOrder = 5;
  content.add(erasePreview);
  $('erase-text').textContent = LASSO_TEXT[lassoPurpose].ready;
  $('erase-do').hidden = false;
  $('erase-again').hidden = false;
}

lassoLayer.addEventListener('pointerdown', (e) => {
  if (lassoNdc) return;
  drawing = true;
  lassoLayer.setPointerCapture(e.pointerId);
  const rect = lassoLayer.getBoundingClientRect();
  lasso = [[e.clientX - rect.left, e.clientY - rect.top]];
});
lassoLayer.addEventListener('pointermove', (e) => {
  if (!drawing) return;
  const rect = lassoLayer.getBoundingClientRect();
  const last = lasso.at(-1);
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  if (Math.hypot(x - last[0], y - last[1]) > 3) {
    lasso.push([x, y]);
    drawLasso(false);
  }
});
lassoLayer.addEventListener('pointerup', () => {
  if (!drawing) return;
  drawing = false;
  if (lasso.length < 3) {
    resetLasso();
    return;
  }
  drawLasso(true);
  const rect = lassoLayer.getBoundingClientRect();
  // Keep at most 1,500 points (the server accepts 2,000): plenty for any loop.
  const step = Math.ceil(lasso.length / 1500);
  lassoNdc = lasso.filter((_, i) => i % step === 0)
    .map(([x, y]) => [(x / rect.width) * 2 - 1, -(y / rect.height) * 2 + 1]);
  lassoLayer.style.pointerEvents = 'none';  // the loop is done; let the bar take clicks
  previewErase();
});

$('erase-facing').addEventListener('change', () => { if (lassoNdc) previewErase(); });
$('erase-start').addEventListener('click', () => startErase('erase'));
$('part-start').addEventListener('click', () => startErase('part'));
$('erase-again').addEventListener('click', resetLasso);
$('erase-cancel').addEventListener('click', stopErase);
let partSelection = null;  // the loop, kept while the part sheet is open

$('erase-do').addEventListener('click', () => {
  const params = {
    lasso: lassoNdc.flat(),
    view: Array.from(viewMatrix().elements),
    eye: content.worldToLocal(camera.position.clone()).toArray(),
    facing_only: $('erase-facing').checked,
  };
  if (lassoPurpose === 'part') {
    partSelection = params;
    $('part-dialog').showModal();
    return;
  }
  stopErase();
  runAction('erase_area', params);
});

for (const button of document.querySelectorAll('#part-side [data-side]')) {
  button.addEventListener('click', () => {
    for (const b of document.querySelectorAll('#part-side [data-side]')) b.setAttribute('aria-checked', String(b === button));
    $('part-gap-field').hidden = button.dataset.side !== 'outside';
  });
}

$('part-dialog').addEventListener('close', async () => {
  const choice = $('part-dialog').returnValue;
  $('part-dialog').returnValue = '';
  if (choice !== 'apply' || !partSelection) return;
  const params = {
    ...partSelection,
    thickness_mm: Number($('part-thickness').value) || 3,
    side: document.querySelector('#part-side [aria-checked="true"]').dataset.side,
    gap_mm: Number($('part-gap').value) || 0,
  };
  partSelection = null;
  stopErase();
  setBusy(true);
  showStatus('Making the part…', 'busy');
  try {
    const state = await request(`api/doc/${docId}/new-model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'part_from_area', params }),
    });
    docId = state.doc_id;
    addTab(state.doc_id, state.name);
    await showState(state, { keepView: false });
    showStatus(`${state.notice}. It opened as a new model; the original is in the other tab.`);
  } catch (err) {
    showStatus(err.message, 'error');
  } finally {
    setBusy(false);
  }
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !lassoLayer.hidden) stopErase(); });

// ---------------------------------------------------------------- best way to print

let bestOptions = [];

async function openBest() {
  if (!docId || busy) return;
  $('best-choices').replaceChildren();
  $('best-intro').textContent = 'Trying different ways to place it…';
  $('best-dialog').showModal();
  let advice;
  try {
    advice = await request(`api/doc/${docId}/orientations`);
  } catch (err) {
    $('best-intro').textContent = err.message;
    return;
  }
  bestOptions = advice.options;
  const now = advice.current;
  $('best-intro').textContent = `As it is now: about ${fmt(now.support_cm3, 1)} cm³ of support, ${fmt(now.height_mm, 0)} mm tall. Pick a way to place it:`;
  bestOptions.forEach((option, i) => {
    const button = document.createElement('button');
    button.type = 'submit';
    button.value = `best-${i}`;
    const img = document.createElement('img');
    img.alt = '';
    img.src = renderThumb(option.down);
    const title = document.createElement('strong');
    title.textContent = option.title;
    const numbers = document.createElement('span');
    numbers.className = 'numbers';
    numbers.textContent = `Support ≈ ${fmt(option.support_cm3, 1)} cm³ · ${fmt(option.height_mm, 0)} mm tall`;
    button.append(img, title, numbers, document.createTextNode(option.why));
    $('best-choices').append(button);
  });
}

$('best-open').addEventListener('click', openBest);
$('best-dialog').addEventListener('close', () => {
  const choice = $('best-dialog').returnValue;
  $('best-dialog').returnValue = '';
  const match = /^best-(\d+)$/.exec(choice);
  if (match && bestOptions[Number(match[1])]) {
    const [x, y, z] = bestOptions[Number(match[1])].down;
    runAction('set_bottom', { down_x: x, down_y: y, down_z: z });
  }
});

// Overhangs: shade surfaces facing down more steeply than 45° (they need support).
let overhangShade = null;

function applyOverhangs() {
  if (overhangShade) {
    overhangShade.geometry.dispose();
    overhangShade.parent?.remove(overhangShade);
    overhangShade = null;
  }
  if (!$('toggle-overhang').checked || !content || !currentGeometry) return;
  const p = currentGeometry.getAttribute('position').array;
  let low = Infinity;
  for (let i = 2; i < p.length; i += 3) low = Math.min(low, p[i]);
  const picked = [];
  const limit = -Math.cos(Math.PI / 4);
  for (let i = 0; i < p.length; i += 9) {
    const ux = p[i + 3] - p[i], uy = p[i + 4] - p[i + 1], uz = p[i + 5] - p[i + 2];
    const vx = p[i + 6] - p[i], vy = p[i + 7] - p[i + 1], vz = p[i + 8] - p[i + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    if (nz / len > limit) continue;
    if (Math.min(p[i + 2], p[i + 5], p[i + 8]) <= low + 0.3) continue;  // resting on the bed
    for (let k = 0; k < 9; k++) picked.push(p[i + k]);
  }
  if (!picked.length) {
    showStatus('Nothing overhangs: this prints without supports as it is.');
    return;
  }
  let area = 0;
  for (let i = 0; i < picked.length; i += 9) {
    const ux = picked[i + 3] - picked[i], uy = picked[i + 4] - picked[i + 1], uz = picked[i + 5] - picked[i + 2];
    const vx = picked[i + 6] - picked[i], vy = picked[i + 7] - picked[i + 1], vz = picked[i + 8] - picked[i + 2];
    area += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
  }
  showStatus(`About ${fmt(area / 100, 1)} cm² overhangs and will need support (shown in orange; look from below). Try "Best way to print…".`);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(picked, 3));
  overhangShade = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    color: 0xff9f0a, transparent: true, opacity: 0.6, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  }));
  overhangShade.renderOrder = 4;
  content.add(overhangShade);
}

$('toggle-overhang').addEventListener('change', () => {
  applyOverhangs();
  if (!$('toggle-overhang').checked) $('status').hidden = true;
});

// Rough spots: colour the surface green where it is clean and red where it
// is rough (scanner noise). Worked out by the server for the shown triangles.
let roughShade = null;

function roughColour(level) {
  // green → yellow → red
  const t = level / 255;
  const green = new THREE.Color(0x34c759), yellow = new THREE.Color(0xffcc00), red = new THREE.Color(0xff3b30);
  return t < 0.5 ? green.lerp(yellow, t * 2) : yellow.lerp(red, (t - 0.5) * 2);
}

async function applyRoughness() {
  if (roughShade) {
    roughShade.geometry.dispose();
    roughShade.parent?.remove(roughShade);
    roughShade = null;
  }
  if (!$('toggle-rough').checked || !content || !currentGeometry) return;
  const geometry = currentGeometry;
  const forDoc = docId;
  let data;
  try {
    data = await request(`api/doc/${docId}/roughness`);
  } catch (err) {
    showStatus(err.message, 'error');
    return;
  }
  if (forDoc !== docId || geometry !== currentGeometry || !$('toggle-rough').checked || roughShade) return;
  const levels = Uint8Array.from(atob(data.levels), (c) => c.charCodeAt(0));
  const position = geometry.getAttribute('position');
  if (levels.length * 3 !== position.count) return;
  const colours = new Float32Array(position.count * 3);
  const cache = new Map();
  for (let f = 0; f < levels.length; f++) {
    let c = cache.get(levels[f]);
    if (!c) { c = roughColour(levels[f]); cache.set(levels[f], c); }
    for (let k = 0; k < 3; k++) colours.set([c.r, c.g, c.b], (f * 3 + k) * 3);
  }
  const shade = new THREE.BufferGeometry();
  shade.setAttribute('position', position.clone());
  shade.setAttribute('color', new THREE.Float32BufferAttribute(colours, 3));
  shade.computeVertexNormals();
  roughShade = new THREE.Mesh(shade, roughMaterial);
  roughShade.renderOrder = 3;
  content.add(roughShade);
  const share = Math.round(data.rough_share * 100);
  if (toolActive()) return;  // brushing: the colours say enough
  showStatus(share > 0
    ? `About ${share}% of the surface is rough (red). The Smooth brush in Sculpt calms rough areas.`
    : 'The surface looks clean: nothing rough.');
}

async function applyColours() {
  if (colourShade) {
    colourShade.geometry.dispose();
    colourShade.parent?.remove(colourShade);
    colourShade = null;
  }
  if (!$('toggle-colour').checked || $('colour-toggle').hidden || !content || !currentGeometry) return;
  const geometry = currentGeometry;
  const forDoc = docId;
  let bytes;
  try {
    const res = await fetch(`api/doc/${docId}/colours`);
    if (!res.ok) return;
    bytes = new Uint8Array(await res.arrayBuffer());
  } catch {
    return;
  }
  if (forDoc !== docId || geometry !== currentGeometry || !$('toggle-colour').checked || colourShade) return;
  const position = geometry.getAttribute('position');
  if (bytes.length !== position.count * 3) return;
  // Scan colours are sRGB; three.js works in linear light, so convert them
  // or they would look washed out.
  const linear = new Float32Array(256);
  for (let v = 0; v < 256; v++) {
    const c = v / 255;
    linear[v] = c < 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  }
  const colours = new Float32Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) colours[i] = linear[bytes[i]];
  const shade = new THREE.BufferGeometry();
  shade.setAttribute('position', position.clone());
  shade.setAttribute('color', new THREE.Float32BufferAttribute(colours, 3));
  colourShade = new THREE.Mesh(shade, colourMaterial);
  colourShade.renderOrder = 2;
  content.add(colourShade);
}

$('toggle-colour').addEventListener('change', applyColours);

// A coin on the bed beside the model, so its real size is easy to picture.
const COIN_MM = { diameter: 23.25, thickness: 2.33 };
const coinMaterial = new THREE.MeshStandardMaterial({ color: 0xf2cf66, metalness: 0.25, roughness: 0.4 });
let coin = null;

function applyCoin() {
  if (coin) { coin.geometry.dispose(); coin.parent?.remove(coin); coin = null; }
  if (!$('toggle-coin').checked || !content || !currentGeometry) return;
  const box = new THREE.Box3().setFromBufferAttribute(currentGeometry.getAttribute('position'));
  const r = COIN_MM.diameter / 2;
  // three.js cylinders stand along Y; turn it so it lies flat (model Z is up).
  coin = new THREE.Mesh(new THREE.CylinderGeometry(r, r, COIN_MM.thickness, 64), coinMaterial);
  coin.rotation.x = Math.PI / 2;
  coin.position.set(box.max.x + Math.max(8, r), (box.min.y + box.max.y) / 2, COIN_MM.thickness / 2);
  modelRoot.add(coin);
}

$('toggle-coin').addEventListener('change', () => {
  applyCoin();
  if ($('toggle-coin').checked && coin) showStatus('The gold disk beside the model is a 23 mm coin, to show the real size.');
  try { localStorage.setItem('meshright.coin', $('toggle-coin').checked ? '1' : ''); } catch { /* not saved */ }
});
try { $('toggle-coin').checked = localStorage.getItem('meshright.coin') === '1'; } catch { /* default off */ }

// What changed: green where the surface is as in the original file, red
// where repairs moved it. Uses the same colours as Rough spots.
let changeShade = null;

async function applyChanges() {
  if (changeShade) {
    changeShade.geometry.dispose();
    changeShade.parent?.remove(changeShade);
    changeShade = null;
  }
  if (!$('toggle-changes').checked || !content || !currentGeometry) return;
  const geometry = currentGeometry;
  const forDoc = docId;
  let data;
  try {
    data = await request(`api/doc/${docId}/changes`);
  } catch (err) {
    showStatus(err.message, 'error');
    return;
  }
  if (forDoc !== docId || geometry !== currentGeometry || !$('toggle-changes').checked || changeShade) return;
  const levels = Uint8Array.from(atob(data.levels), (c) => c.charCodeAt(0));
  const position = geometry.getAttribute('position');
  if (levels.length * 3 !== position.count) return;
  const colours = new Float32Array(position.count * 3);
  const palette = new Map();
  for (let f = 0; f < levels.length; f++) {
    let c = palette.get(levels[f]);
    if (!c) { c = roughColour(levels[f]); palette.set(levels[f], c); }
    for (let k = 0; k < 3; k++) colours.set([c.r, c.g, c.b], (f * 3 + k) * 3);
  }
  const shade = new THREE.BufferGeometry();
  shade.setAttribute('position', position.clone());
  shade.setAttribute('color', new THREE.Float32BufferAttribute(colours, 3));
  changeShade = new THREE.Mesh(shade, changeMaterial);
  changeShade.renderOrder = 4;
  content.add(changeShade);
  if (toolActive()) return;
  const moved = Math.round(data.moved_share * 100);
  showStatus(moved > 0
    ? `Compared with the original file: ${moved}% of the surface moved more than 0.1 mm (up to ${fmt(data.largest_mm, 2)} mm).`
    : 'Compared with the original file: the surface has not moved.');
}

$('toggle-changes').addEventListener('change', () => {
  applyChanges();
  if (!$('toggle-changes').checked) $('status').hidden = true;
});

$('toggle-rough').addEventListener('change', () => {
  applyRoughness();
  if (!$('toggle-rough').checked) $('status').hidden = true;
});

// ---------------------------------------------------------------- cut in two

let cutter = null;       // the see-through plane showing where the cut goes
let cutterAxis = 'z';

function cutterRange() {
  const box = new THREE.Box3().setFromBufferAttribute(currentGeometry.getAttribute('position'));
  const i = { x: 0, y: 1, z: 2 }[cutterAxis];
  return [box.min.getComponent(i), box.max.getComponent(i), box];
}

function cutterPosition() {
  const [low, high] = cutterRange();
  return low + (high - low) * Number($('cutter-position').value) / 1000;
}

function placeCutter() {
  if (cutter) {
    cutter.geometry.dispose();
    cutter.parent?.remove(cutter);
  }
  const [, , box] = cutterRange();
  const size = box.getSize(new THREE.Vector3()).multiplyScalar(1.25);
  const centre = box.getCenter(new THREE.Vector3());
  // A plane in model coordinates (Z up), facing along the cut axis.
  const dims = { x: [size.y, size.z], y: [size.x, size.z], z: [size.x, size.y] }[cutterAxis];
  cutter = new THREE.Mesh(
    new THREE.PlaneGeometry(dims[0], dims[1]),
    new THREE.MeshBasicMaterial({ color: 0x0071e3, transparent: true, opacity: 0.25, side: THREE.DoubleSide, depthWrite: false }),
  );
  if (cutterAxis === 'x') cutter.rotation.set(0, Math.PI / 2, 0);
  if (cutterAxis === 'y') cutter.rotation.set(Math.PI / 2, 0, 0);
  const at = cutterPosition();
  cutter.position.set(
    cutterAxis === 'x' ? at : centre.x,
    cutterAxis === 'y' ? at : centre.y,
    cutterAxis === 'z' ? at : centre.z,
  );
  cutter.renderOrder = 6;
  content.add(cutter);
}

function startCutter() {
  if (!docId || !content || busy) return;
  exitModes();
  $('cutter-bar').hidden = false;
  // The pin fit is remembered with the printer; the bar can override it for one cut.
  $('cutter-clearance').value = printer?.clearance_mm ?? 0.3;
  $('status').hidden = true;
  placeCutter();
}

function stopCutter() {
  $('cutter-bar').hidden = true;
  if (cutter) {
    cutter.geometry.dispose();
    cutter.parent?.remove(cutter);
    cutter = null;
  }
}

$('cut-start').addEventListener('click', startCutter);
$('cutter-cancel').addEventListener('click', stopCutter);
$('cutter-position').addEventListener('input', placeCutter);
for (const button of document.querySelectorAll('[data-cut-axis]')) {
  button.addEventListener('click', () => {
    cutterAxis = button.dataset.cutAxis;
    for (const b of document.querySelectorAll('[data-cut-axis]')) b.setAttribute('aria-checked', String(b === button));
    placeCutter();
  });
}
$('cutter-do').addEventListener('click', () => {
  const clearance = Math.min(0.6, Math.max(0.1, Number($('cutter-clearance').value) || 0.3));
  const params = {
    axis: cutterAxis, position_mm: cutterPosition(), pins: $('cutter-pins').checked,
    numbers: $('cutter-numbers').checked, clearance_mm: clearance,
  };
  stopCutter();
  runAction('cut_in_two', params);
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && cutter) stopCutter(); });

// ---------------------------------------------------------------- measure, holes, walls

function modelHitAt(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObject(content.children[0], true)[0];
  if (!hit) return null;
  return { point: content.worldToLocal(hit.point.clone()), normal: hit.face.normal.clone().normalize() };
}

function clickedOnModel(e) {
  return pointerStart && content && Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]) <= 5;
}

function dot(point, color, parent = content) {
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry((lastSpan || 10) * 0.01, 16, 12),
    new THREE.MeshBasicMaterial({ color, depthTest: false }),
  );
  marker.renderOrder = 20;
  marker.position.copy(point);
  parent.add(marker);
  return marker;
}

// Measure: two clicks, the distance between them, and "should be" to resize.
let measuring = false;
let measurePoints = [];
let measureGroup = null;
let measureDistance = 0;

function startMeasure() {
  if (!docId || !content || busy) return;
  exitModes();
  measuring = true;
  measurePoints = [];
  measureGroup = new THREE.Group();
  content.add(measureGroup);
  document.body.classList.add('picking');
  $('measure-bar').hidden = false;
  $('measure-set').hidden = true;
  $('measure-apply').hidden = true;
  $('measure-text').textContent = 'Click two points on the model';
  $('status').hidden = true;
}

function stopMeasure() {
  measuring = false;
  measurePoints = [];
  if (measureGroup) measureGroup.parent?.remove(measureGroup);
  measureGroup = null;
  document.body.classList.remove('picking');
  $('measure-bar').hidden = true;
  $('measure-label').hidden = true;
}

function placeMeasureLabel() {
  const label = $('measure-label');
  if (!measuring || measurePoints.length < 2) {
    label.hidden = true;
    return;
  }
  const mid = measurePoints[0].clone().add(measurePoints[1]).multiplyScalar(0.5);
  const world = content.localToWorld(mid).project(camera);
  label.style.left = `${(world.x + 1) / 2 * viewerEl.clientWidth}px`;
  label.style.top = `${(1 - world.y) / 2 * viewerEl.clientHeight}px`;
  label.hidden = false;
}

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!measuring || !clickedOnModel(e)) return;
  const hit = modelHitAt(e);
  if (!hit) return;
  if (measurePoints.length === 2) {
    measurePoints = [];
    measureGroup.clear();
  }
  measurePoints.push(hit.point);
  dot(hit.point, 0x0071e3, measureGroup);
  if (measurePoints.length === 2) {
    const [a, b] = measurePoints;
    measureDistance = a.distanceTo(b);
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([a, b]),
      new THREE.LineBasicMaterial({ color: 0x0071e3, depthTest: false }),
    );
    line.renderOrder = 19;
    measureGroup.add(line);
    $('measure-label').textContent = `${fmt(measureDistance, 2)} mm`;
    $('measure-text').textContent = `${fmt(measureDistance, 2)} mm between the points.`;
    $('measure-target').value = Number(measureDistance.toFixed(2));
    $('measure-set').hidden = false;
    $('measure-apply').hidden = false;
  } else {
    $('measure-text').textContent = 'Now click the second point';
  }
});

$('measure-start').addEventListener('click', startMeasure);
$('measure-cancel').addEventListener('click', stopMeasure);
$('measure-apply').addEventListener('click', () => {
  const target = Number($('measure-target').value);
  if (!(target > 0) || !(measureDistance > 0)) return;
  const factor = target / measureDistance;
  stopMeasure();
  runAction('scale', { factor });
});

// Add a hole: click the surface, choose width and depth.
let holing = false;
let holeSpot = null;
let holePreview = null;

function startHole() {
  if (!docId || !content || busy) return;
  exitModes();
  // A hole needs a closed model; say so now, not after the user has placed it.
  const open = (lastState?.issues || []).find((i) => ['holes', 'non_manifold'].includes(i.code));
  if (open) {
    showStatus(`Add a hole needs a closed model, and this one has a problem: ${open.title.toLowerCase()}. Make it printable first, then add the hole.`);
    return;
  }
  holing = true;
  holeSpot = null;
  document.body.classList.add('picking');
  $('hole-bar').hidden = false;
  $('hole-do').disabled = true;
  $('hole-text').textContent = 'Click where the hole should go';
  $('status').hidden = true;
}

function clearHolePreview() {
  if (holePreview) {
    holePreview.geometry.dispose();
    holePreview.parent?.remove(holePreview);
    holePreview = null;
  }
}

function stopHole() {
  holing = false;
  holeSpot = null;
  clearHolePreview();
  document.body.classList.remove('picking');
  $('hole-bar').hidden = true;
}

function showHolePreview() {
  clearHolePreview();
  if (!holeSpot) return;
  const diameter = Math.max(Number($('hole-diameter').value) || 3.2, 0.5);
  const depthValue = Number($('hole-depth').value) || 0;
  const depth = depthValue > 0 ? depthValue : (lastSpan || 50);
  const geometry = new THREE.CylinderGeometry(diameter / 2, diameter / 2, depth, 32);
  geometry.translate(0, -depth / 2, 0);  // starts at the surface, goes in
  holePreview = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0xff3b30, transparent: true, opacity: 0.45, depthTest: false }));
  holePreview.renderOrder = 18;
  holePreview.position.copy(holeSpot.point);
  holePreview.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), holeSpot.normal);
  content.add(holePreview);
}

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!holing || !clickedOnModel(e)) return;
  const hit = modelHitAt(e);
  if (!hit) return;
  holeSpot = hit;
  $('hole-do').disabled = false;
  $('hole-text').textContent = 'Here? Adjust the size, or click somewhere else';
  showHolePreview();
});

$('hole-start').addEventListener('click', startHole);
$('hole-cancel').addEventListener('click', stopHole);
$('hole-diameter').addEventListener('input', showHolePreview);
$('hole-depth').addEventListener('input', showHolePreview);
$('hole-do').addEventListener('click', () => {
  if (!holeSpot) return;
  const params = {
    point: holeSpot.point.toArray(),
    direction: holeSpot.normal.clone().negate().toArray(),
    diameter_mm: Number($('hole-diameter').value) || 3.2,
    depth_mm: Number($('hole-depth').value) || 0,
  };
  stopHole();
  runAction('add_hole', params);
});

// Check walls: mark spots thinner than the printer can make.
let wallDots = null;
let wallScale = null;

function clearWallDots() {
  if (wallDots) {
    wallDots.geometry.dispose();
    wallDots.parent?.remove(wallDots);
    wallDots = null;
  }
}

async function checkWalls() {
  if (!docId || busy) return;
  exitModes();
  clearWallDots();
  wallScale = null;
  $('walls-scale').hidden = true;
  $('walls-text').textContent = 'Measuring the walls…';
  $('walls-dialog').showModal();
  let result;
  try {
    result = await request(`api/doc/${docId}/wall-thickness?flexible=${cleanupPreset === 'flexible'}`);
  } catch (err) {
    $('walls-text').textContent = err.message;
    return;
  }
  if (result.thin_share === 0) {
    $('walls-text').textContent = `All walls are at least ${fmt(result.thinnest_mm, 2)} mm thick. That is fine for your printer (it needs about ${fmt(result.limit_mm, 1)} mm).`;
    return;
  }
  const points = result.thin_spots.flat();
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  wallDots = new THREE.Points(geometry, new THREE.PointsMaterial({ color: 0xa855f7, size: 6, sizeAttenuation: false, depthTest: false }));
  wallDots.renderOrder = 17;
  content.add(wallDots);
  $('walls-text').textContent =
    `Some walls are thinner than ${fmt(result.limit_mm, 1)} mm (the thinnest is ${fmt(result.thinnest_mm, 2)} mm), about ` +
    `${fmt(result.thin_share * 100, 0)}% of the surface. They are marked in purple and may print weak or not at all.` +
    (result.scale_to_fix && result.scale_to_fix <= 3 ? ` Making the model ${fmt(result.scale_to_fix, 2)}× bigger would fix it.` : ' Make them thicker in your design, or print with a smaller nozzle.');
  if (result.scale_to_fix && result.scale_to_fix <= 3) {
    wallScale = result.scale_to_fix;
    $('walls-scale').textContent = `Scale up ×${fmt(wallScale, 2)}`;
    $('walls-scale').hidden = false;
  }
}

$('walls-check').addEventListener('click', checkWalls);

$('hollow-drain').addEventListener('change', () => { $('hollow-hole').disabled = !$('hollow-drain').checked; });
$('hollow-open').addEventListener('click', () => {
  if (!docId || busy) return;
  exitModes();
  $('hollow-filament').hidden = !(printerChosen && printer.technology === 'filament');
  $('hollow-dialog').showModal();
});
$('hollow-dialog').addEventListener('close', () => {
  if ($('hollow-dialog').returnValue === 'apply') {
    const drain = $('hollow-drain').checked;
    const hole = Math.min(30, Math.max(1, Number($('hollow-hole').value) || 3));
    runAction('hollow', { wall_mm: Number($('hollow-wall').value) || 2, drain_holes: drain, hole_mm: hole }).then((ok) => {
      // The holes are on the underside, where the starting view never looks.
      if (ok && drain) window.dispatchEvent(new CustomEvent('meshright:look', { detail: { dir: [0.35, -1, 0.5] } }));
    });
  }
  $('hollow-dialog').returnValue = '';
});
$('bust-open').addEventListener('click', () => {
  if (!docId || busy) return;
  exitModes();
  $('bust-dialog').showModal();
});
for (const button of document.querySelectorAll('#bust-base [data-base]')) {
  button.addEventListener('click', () => {
    for (const b of document.querySelectorAll('#bust-base [data-base]')) b.setAttribute('aria-checked', String(b === button));
  });
}
$('bust-dialog').addEventListener('close', () => {
  if ($('bust-dialog').returnValue === 'apply') {
    const base = document.querySelector('#bust-base [aria-checked="true"]').dataset.base;
    runAction('make_bust', { height_mm: Number($('bust-height').value) || 100, base });
  }
  $('bust-dialog').returnValue = '';
});
$('walls-dialog').addEventListener('close', () => {
  if ($('walls-dialog').returnValue === 'scale' && wallScale) {
    clearWallDots();
    runAction('scale', { factor: wallScale });
  }
  $('walls-dialog').returnValue = '';
});

// ---------------------------------------------------------------- merge another scan

let mergeScan = null;     // { id, name }
let mergeGroup = null;    // the added scan, shown in orange beside the model
let mergeBase = [];       // spots on the model (model coordinates)
let mergeAdded = [];      // matching spots on the added scan (its own coordinates)
let mergeMarkers = null;

const addedMaterial = new THREE.MeshStandardMaterial({ color: 0xf0a04b, roughness: 0.6, flatShading: true, side: THREE.DoubleSide });

function mergeMarker(parent, point, color) {
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry((lastSpan || 10) * 0.012, 16, 12),
    new THREE.MeshBasicMaterial({ color, depthTest: false }),
  );
  marker.renderOrder = 20;
  marker.position.copy(point);
  parent.add(marker);
  return marker;
}

function updateMergeBar() {
  const pairs = Math.min(mergeBase.length, mergeAdded.length);
  const onBase = mergeBase.length === mergeAdded.length;
  const n = pairs + 1;
  $('merge-text').textContent = onBase
    ? (pairs >= 3
      ? `${pairs} pairs matched. Add more for a better fit, or ${mergeScan?.kind === 'join' ? 'Join' : 'Merge'}.`
      : `Pair ${n} of 3: click a spot on the blue model`)
    : `Pair ${n}: now click the ${mergeScan?.kind === 'join' ? 'spot it touches on the orange piece' : 'same spot on the orange scan'}`;
  $('merge-do').disabled = pairs < 3 || !onBase;
  $('merge-undo').disabled = mergeBase.length === 0;
}

async function startMerge(file, kind = 'merge') {
  if (!docId || !content || busy) return;
  exitModes();
  setBusy(true);
  showStatus(`Opening ${file.name}…`, 'busy');
  try {
    const body = new FormData();
    body.append('file', file);
    const scan = await uploadWithProgress(`api/doc/${docId}/add-scan`, body, () => {});
    const res = await fetch(`api/scan/${scan.scan_id}/mesh`);
    if (!res.ok) throw new Error('Could not show the added scan.');
    const geometry = new STLLoader().parse(await res.arrayBuffer());
    mergeScan = { id: scan.scan_id, name: scan.name, kind };
    $('merge-do').textContent = kind === 'join' ? 'Join' : 'Merge';
    showAddedScan(geometry);
    mergeBase = [];
    mergeAdded = [];
    $('merge-bar').hidden = false;
    $('status').hidden = true;
    if (kind === 'join') showTip('join', 'Click three or more spots on the break surface of the blue model, each followed by the spot it touches on the orange piece. Spread them out across the break.');
    else showTip('merge', TIPS.merge);
    document.body.classList.add('picking');
    updateMergeBar();
  } catch (err) {
    showStatus(err.message, 'error');
  } finally {
    setBusy(false);
  }
}

// Place the added scan to the right of the model, on the same level, and
// frame both.
function showAddedScan(geometry) {
  clearAddedScan();
  geometry.computeBoundingBox();
  const baseBox = new THREE.Box3().setFromBufferAttribute(currentGeometry.getAttribute('position'));
  const addedBox = geometry.boundingBox;
  const gap = Math.max(baseBox.max.x - baseBox.min.x, 1) * 0.3;
  const inner = new THREE.Mesh(geometry, addedMaterial);
  mergeGroup = new THREE.Group();
  mergeGroup.add(inner);
  mergeGroup.position.set(
    baseBox.max.x + gap - addedBox.min.x,
    (baseBox.min.y + baseBox.max.y) / 2 - (addedBox.min.y + addedBox.max.y) / 2,
    baseBox.min.z - addedBox.min.z,
  );
  content.add(mergeGroup);
  mergeMarkers = new THREE.Group();
  content.add(mergeMarkers);
  frameAll();
}

function clearAddedScan() {
  if (mergeGroup) {
    mergeGroup.children[0].geometry.dispose();
    mergeGroup.parent?.remove(mergeGroup);
  }
  if (mergeMarkers) mergeMarkers.parent?.remove(mergeMarkers);
  mergeGroup = null;
  mergeMarkers = null;
}

function stopMerge() {
  clearAddedScan();
  mergeScan = null;
  $('merge-bar').hidden = true;
  document.body.classList.remove('picking');
}

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!mergeScan || !pointerStart || !content) return;
  if (Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]) > 5) return;
  const onBase = mergeBase.length === mergeAdded.length;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const target = onBase ? content.children[0] : mergeGroup;
  const hit = raycaster.intersectObject(target, true)[0];
  if (!hit) {
    showStatus(onBase ? 'Click on the blue model.' : 'Click on the orange scan.', 'error');
    return;
  }
  const inContent = content.worldToLocal(hit.point.clone());
  if (onBase) {
    mergeBase.push(inContent.toArray());
    mergeMarker(mergeMarkers, inContent, 0x0071e3);
  } else {
    const own = mergeGroup.worldToLocal(hit.point.clone());
    mergeAdded.push(own.toArray());
    mergeMarker(mergeMarkers, inContent, 0xd9730d);
  }
  updateMergeBar();
});

$('merge-input').addEventListener('change', (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (file) startMerge(file);
});
$('merge-cancel').addEventListener('click', stopMerge);
$('merge-undo').addEventListener('click', () => {
  if (mergeAdded.length === mergeBase.length) mergeAdded.pop();
  else mergeBase.pop();
  if (mergeMarkers?.children.length) mergeMarkers.remove(mergeMarkers.children.at(-1));
  updateMergeBar();
});
$('merge-do').addEventListener('click', () => {
  const params = { scan: mergeScan.id, added_points: mergeAdded, base_points: mergeBase };
  const action = mergeScan.kind === 'join' ? 'join_piece' : 'merge_scan';
  stopMerge();
  runAction(action, params);
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && mergeScan) stopMerge(); });

// ---------------------------------------------------------------- scan repair tools

// What each tool's settings are called on the page. The limits and starting
// values come from the server's own list, so the two cannot drift apart.
const TOOLS = {
  scan_to_print: {
    compare: true,
    title: 'Smooth and shrink', go: 'Go',
    sub: 'For a grainy or very heavy scan. Removes the scan table, smooths the surface, brings the triangle count down to what you choose and closes the model.',
    fields: { target_triangles: { label: 'How much detail to keep', unit: 'triangles', step: 10000, levels: { Light: 50000, Standard: 100000, Fine: 250000 }, tip: 'Standard suits most prints. Fine keeps more surface detail and makes a bigger file.' } },
  },
  remove_base: {
    title: 'Remove scan table', go: 'Remove',
    sub: 'Cuts away the table or turntable the scanner picked up under the object, then closes the bottom.',
    fields: { margin_mm: { label: 'Cut this far above the table', unit: 'mm', step: 0.1, tip: 'A little clearance so no trace of the table is left on the model.' } },
  },
  smooth_scan: {
    title: 'Smooth scan', go: 'Smooth',
    sub: 'Takes the grainy noise off a scanned surface without shrinking the model.',
    fields: { strength: { label: 'How much', choices: { light: 'Light, keeps the most detail', medium: 'Medium', heavy: 'Heavy, cleanest surface' } } },
  },
  remove_spikes: {
    title: 'Remove spikes', go: 'Remove',
    sub: 'Presses down the sharp needles a scanner leaves where it misread the surface. Only each spike and the points touching it move. Everything else stays exactly where it is.',
    fields: { strength: { label: 'Which spikes', choices: { standard: 'Standard', gentle: 'Gentle, only the tallest needles' } } },
    hint: 'A real point as sharp as a needle counts as a spike too. For an all-over grainy surface use Smooth scan.',
  },
  remesh: {
    compare: true,
    title: 'Even out triangles', go: 'Even out',
    sub: 'Rebuilds the surface from triangles that are all about the same size. The shape stays the same. Sculpting and smoothing work better afterwards.',
    fields: { target_triangles: { label: 'Triangles to aim for', step: 5000 } },
    options: { smooth: 'Smooth lightly afterwards' },
    hint: 'Very thin walls can be too fine for a low triangle count. MeshRight then uses a plainer method and tells you so.',
  },
  set_origin: {
    title: 'Set origin', go: 'Move',
    sub: 'Moves the model so a chosen spot sits at zero on every axis. Handy before measuring it or taking it into CAD. The shape does not change.',
    fields: { where: { label: 'Spot to put at zero', choices: { bottom_centre: 'Middle of the underside', centre: 'Middle of the model', corner: 'Lowest left front corner' } } },
  },
  repair_wound: {
    title: 'Repair a wound', go: 'Repair',
    sub: 'For a ragged hole where a piece broke off or the scanner missed a patch. Smooths the rim of the hole only, then fills it. The rest of the model is not moved.',
    fields: {
      smooth_passes: { label: 'Rim smoothing', unit: 'passes', step: 1, levels: { None: 0, Light: 4, Standard: 8, Strong: 15 }, tip: 'Stronger smoothing tidies a rougher rim. None fills the hole without smoothing.' },
      max_hole_edges: { label: 'Biggest hole to fill', unit: 'edges', step: 10, levels: { Small: 150, Medium: 600, Large: 2000 }, tip: 'Raise it if the hole is not being filled. Custom counts the edges round the rim of the hole.' },
    },
  },
  symmetry_repair: {
    title: 'Mirror repair', go: 'Repair',
    sub: 'For a part that should be the same on both sides. MeshRight finds the mirror line and rebuilds the damaged side as a mirror image of the good side.',
    fields: { keep: { label: 'Good side', choices: { auto: 'Let MeshRight choose', positive: 'Side A', negative: 'Side B' } } },
    hint: 'If the wrong side was copied, press Undo and pick the other side.',
  },
  seam_polish: {
    title: 'Polish seam', go: 'Polish',
    sub: 'Smooths the line where a broken piece was joined back on. Use it straight after Join a broken piece: only a narrow band along the join is touched. After any other step MeshRight no longer knows where the join is and tidies the whole model.',
    fields: { detail_mm: { label: 'Most the surface may move', unit: 'mm', step: 0.1 } },
  },
  curvature_map: { title: 'Curvature map' },
  prepare_for_cad: {
    compare: true,
    title: 'Prepare for CAD', go: 'Prepare',
    sub: 'Gets the model ready to open in a CAD program such as FreeCAD: fewer triangles, standing square on its flat faces, sitting on zero with the origin under its middle. Afterwards use Export, then bring the file into your CAD program as a mesh.',
    fields: { triangles: { label: 'Triangles to keep', step: 500, tip: 'CAD programs turn every triangle into a face. About 10,000 keeps them quick.' } },
    hint: 'Close any holes first (Make Solid) if you want a solid body in CAD and not a hollow skin.',
  },
  measure_for_cad: { title: 'Measure for CAD', note: true },
  check_for_cad: { title: 'CAD check', note: true },
  rebuild_for_cad: { title: 'Rebuild as a clean part' },
  analyse_mold: {
    title: 'Check for a mold', go: 'Check', note: true,
    sub: 'Checks whether the part can be cast in a mold: which way the mold should split, how many pieces it needs and which details would be lost. Nothing on the model is changed.',
    fields: {
      nozzle_mm: { label: 'Nozzle on your printer', unit: 'mm', step: 0.1 },
      min_wall_mm: { label: 'Thinnest wall to allow', unit: 'mm', step: 0.1 },
    },
  },
  make_mold: {
    title: 'Make a mold', go: 'Make the mold',
    sub: 'Builds a printable split mold around the part, with a pouring hole, for casting copies in silicone or resin. Run Check for a mold first to see if the part suits one.',
    fields: {
      wall_mm: { label: 'Mould wall thickness', unit: 'mm', step: 0.5, tip: '0 lets MeshRight choose from the size of the part.' },
      clearance_mm: { label: 'Gap between the halves', unit: 'mm', step: 0.05, tip: 'So the printed halves fit together without sanding.' },
      nozzle_mm: { label: 'Nozzle on your printer', unit: 'mm', step: 0.1 },
    },
    options: { smooth_fine_details: 'Smooth away details too fine to cast', include_clamps: 'Add clamp tabs to hold the halves together' },
  },
  extend_break: {
    title: 'Rebuild a broken end', go: 'Rebuild',
    sub: 'Grows the missing part forward from the spot you clicked.',
    fields: { length_mm: { label: 'How much to rebuild', unit: 'mm', step: 0.5 } },
    options: { follow_curve: 'Follow the bend the part had', taper: 'Follow the way it narrowed or widened' },
  },
};

let toolSpecs = null;   // the server's list of actions, fetched once
let toolOpen = null;    // { action, extra } while the settings dialog is up

async function serverParams(action) {
  if (!toolSpecs) {
    const list = await request('api/actions');
    toolSpecs = Object.fromEntries(list.map((a) => [a.name, a.params]));
  }
  return Object.fromEntries((toolSpecs[action] || []).map((p) => [p.name, p]));
}

function lastReceipt(state) {
  const steps = state.history.steps;
  return steps.length ? steps[state.history.position - 1]?.receipt : null;
}

function showNote(title, text) {
  $('note-title').textContent = title;
  $('note-text').textContent = text;
  $('note-dialog').showModal();
}

// Before and after, side by side, for the tools that change the triangle count.
function compareShot() {
  return { image: renderThumb([0, 0, -1], { wire: true }), triangles: lastState.stats.triangles };
}

function showCompare(before, after) {
  $('compare-before').src = before.image;
  $('compare-after').src = after.image;
  $('compare-before-count').textContent = `${fmt(before.triangles, 0)} triangles`;
  $('compare-after-count').textContent = `${fmt(after.triangles, 0)} triangles`;
  const change = before.triangles ? Math.round((after.triangles / before.triangles - 1) * 100) : 0;
  $('compare-change').textContent = change === 0 ? 'Same triangle count' : `${Math.abs(change)}% ${change < 0 ? 'fewer' : 'more'} triangles`;
  $('compare').hidden = false;
}

function hideCompare() {
  $('compare').hidden = true;
}

$('compare-close').addEventListener('click', hideCompare);

async function runCompared(action, params) {
  const before = compareShot();
  const done = await runAction(action, params);
  // Nothing to compare when the tool left the triangle count alone.
  if (done && lastState && currentGeometry && lastState.stats.triangles !== before.triangles) showCompare(before, compareShot());
  return done;
}

function runTool(action, params) {
  const tool = TOOLS[action];
  if (tool?.compare && lastState && currentGeometry) return runCompared(action, params);
  if (!tool?.note) return runAction(action, params);
  // The answer is several lines long, so it gets a dialog and not the status line.
  return change('action', { action, params }, (state) => {
    const text = lastReceipt(state);
    $('status').hidden = true;
    if (text) showNote(tool.title, text);
    return null;
  }, BUSY_TEXT[action]);
}

// A row of named choices that stand for a number, with Custom for an exact one.
function levelField(name, f, p) {
  const box = document.createElement('div');
  box.className = 'field levels';
  if (f.tip) box.title = f.tip;
  const span = document.createElement('span');
  span.textContent = f.label;
  const group = document.createElement('div');
  group.className = 'segmented';
  group.setAttribute('role', 'radiogroup');
  group.setAttribute('aria-label', f.label);
  const exact = document.createElement('label');
  exact.className = 'field exact';
  const input = document.createElement('input');
  input.type = 'number';
  if (p.minimum != null) input.min = p.minimum;
  if (p.maximum != null) input.max = p.maximum;
  input.step = f.step ?? 1;
  input.dataset.param = name;
  input.setAttribute('aria-label', `${f.label}, exact value`);
  exact.append(input);
  if (f.unit) {
    const em = document.createElement('em');
    em.textContent = f.unit;
    exact.append(em);
  }
  const values = Object.values(f.levels);
  const start = values.includes(p.default) ? p.default : values[Math.min(1, values.length - 1)];
  input.value = start;
  exact.hidden = true;
  const pick = (button, value) => {
    for (const b of group.children) b.setAttribute('aria-checked', String(b === button));
    exact.hidden = value !== null;
    if (value !== null) input.value = value;
    else input.focus();
    input.dispatchEvent(new Event('input', { bubbles: true }));
  };
  for (const [text, value] of [...Object.entries(f.levels), ['Custom', null]]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = text;
    button.setAttribute('role', 'radio');
    button.setAttribute('aria-checked', String(value === start));
    button.addEventListener('click', () => pick(button, value));
    group.append(button);
  }
  box.append(span, group, exact);
  return box;
}

async function openTool(action, extra = {}) {
  if (!docId || busy) return;
  const tool = TOOLS[action];
  if (!tool.fields && !tool.options) {
    exitModes();
    runTool(action, extra);
    return;
  }
  let params;
  try {
    params = await serverParams(action);
  } catch (err) {
    showStatus(err.message, 'error');
    return;
  }
  $('tool-title').textContent = tool.title;
  $('tool-sub').textContent = tool.sub;
  $('tool-apply').textContent = tool.go;
  $('tool-hint').textContent = tool.hint || '';
  $('tool-hint').hidden = !tool.hint;
  const fields = $('tool-fields');
  fields.replaceChildren();
  for (const [name, f] of Object.entries(tool.fields || {})) {
    const p = params[name] || {};
    const label = document.createElement('label');
    label.className = 'field';
    if (f.tip) label.title = f.tip;
    const span = document.createElement('span');
    span.textContent = f.label;
    let input;
    if (f.levels) {
      fields.append(levelField(name, f, p));
      continue;
    }
    if (f.choices) {
      input = document.createElement('select');
      for (const [value, text] of Object.entries(f.choices)) input.add(new Option(text, value));
      input.value = p.default ?? Object.keys(f.choices)[0];
    } else {
      input = document.createElement('input');
      input.type = 'number';
      if (p.minimum != null) input.min = p.minimum;
      if (p.maximum != null) input.max = p.maximum;
      input.step = f.step ?? 1;
      input.value = p.default ?? '';
      input.required = true;
    }
    input.dataset.param = name;
    label.append(span, input);
    if (f.unit) {
      const em = document.createElement('em');
      em.textContent = f.unit;
      label.append(em);
    }
    fields.append(label);
  }
  const options = $('tool-options');
  options.replaceChildren();
  for (const [name, text] of Object.entries(tool.options || {})) {
    const li = document.createElement('li');
    const label = document.createElement('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = params[name]?.default !== false;
    box.dataset.param = name;
    label.append(box, text);
    li.append(label);
    options.append(li);
  }
  $('tool-live').hidden = true;
  toolOpen = { action, extra };
  if (tool.live) tool.live(fields);
  $('tool-dialog').showModal();
}

$('tool-dialog').addEventListener('close', () => {
  const open = toolOpen;
  toolOpen = null;
  const apply = $('tool-dialog').returnValue === 'apply';
  $('tool-dialog').returnValue = '';
  if (!open || !apply) {
    stopSpots();
    return;
  }
  const params = { ...TOOLS[open.action].fixed, ...open.extra };
  for (const el of $('tool-dialog').querySelectorAll('[data-param]')) {
    if (el.type === 'checkbox') params[el.dataset.param] = el.checked;
    else if (el.tagName === 'SELECT') params[el.dataset.param] = el.value;
    else {
      const lo = el.min === '' ? -Infinity : Number(el.min);
      const hi = el.max === '' ? Infinity : Number(el.max);
      params[el.dataset.param] = Math.min(hi, Math.max(lo, Number(el.value) || 0));
    }
  }
  runTool(open.action, params);
});

for (const button of document.querySelectorAll('[data-tool]')) {
  button.addEventListener('click', () => openTool(button.dataset.tool));
}

// ---------------------------------------------------------------- outline drawing for CAD

let outlineTimer = null;
let outlineTurn = 0;

function outlineUrl(format, save) {
  const at = Number($('outline-at').value) / 100;
  return `api/doc/${docId}/outline?axis=${$('outline-axis').value}&at=${at}&format=${format}${save ? '&download=true' : ''}`;
}

async function drawOutline() {
  const turn = ++outlineTurn;
  const text = $('outline-text');
  const view = $('outline-preview');
  let res;
  try {
    res = await fetch(outlineUrl('svg', false));
  } catch {
    if (turn === outlineTurn) text.textContent = 'Could not reach MeshRight. Is it still running?';
    return;
  }
  if (turn !== outlineTurn) return;  // the slider has moved on
  const ok = res.ok;
  $('outline-dxf').disabled = !ok;
  $('outline-svg').disabled = !ok;
  if (!ok) {
    view.removeAttribute('src');
    text.textContent = errorText(await res.json().catch(() => ({})), res.status);
    return;
  }
  const blob = await res.blob();
  if (turn !== outlineTurn) return;
  if (view.src) URL.revokeObjectURL(view.src);
  view.src = URL.createObjectURL(blob);
  const shapes = Number(res.headers.get('x-outline-shapes'));
  const circles = Number(res.headers.get('x-outline-circles'));
  const open = Number(res.headers.get('x-outline-open'));
  let line = `Cut ${res.headers.get('x-outline-height')} mm along a model ${res.headers.get('x-outline-span')} mm long: `
    + `${shapes} outline${shapes === 1 ? '' : 's'}`;
  if (circles) line += `, ${circles} of them round`;
  line += '.';
  if (open) line += ` ${open} did not close into a loop, because the model has holes there. Run Make Solid first for a clean drawing.`;
  text.textContent = line;
}

function queueOutline() {
  clearTimeout(outlineTimer);
  outlineTimer = setTimeout(drawOutline, 120);
}

$('outline-start').addEventListener('click', () => {
  if (!docId || busy) return;
  exitModes();
  $('outline-text').textContent = 'Cutting…';
  $('outline-dialog').showModal();
  drawOutline();
});
$('outline-axis').addEventListener('change', drawOutline);
$('outline-at').addEventListener('input', queueOutline);
for (const format of ['dxf', 'svg']) {
  $(`outline-${format}`).addEventListener('click', async () => {
    try {
      await download(outlineUrl(format, true), `outline.${format}`);
      $('outline-text').textContent = `Saved as ${format.toUpperCase()}, in millimetres. If your CAD program asks for units, choose mm.`;
    } catch (err) {
      $('outline-text').textContent = err.message;
    }
  });
}
$('outline-dialog').addEventListener('close', () => {
  outlineTurn += 1;
  clearTimeout(outlineTimer);
  const view = $('outline-preview');
  if (view.src) URL.revokeObjectURL(view.src);
  view.removeAttribute('src');
});

$('join-input').addEventListener('change', (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (file) startMerge(file, 'join');
});

// Repair accuracy: add the file as it was before the repair, then colour the
// model by how far each part of the surface now sits from it.
$('accuracy-input').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file || !docId || busy) return;
  exitModes();
  setBusy(true);
  showStatus(`Opening ${file.name}…`, 'busy');
  let scan;
  try {
    const body = new FormData();
    body.append('file', file);
    scan = await uploadWithProgress(`api/doc/${docId}/add-scan`, body, () => {});
  } catch (err) {
    showStatus(err.message, 'error');
    return;
  } finally {
    setBusy(false);
  }
  runAction('deviation_map', { reference: scan.scan_id });
});

// ---- clicking spots on the model: one for a broken end, several for a photo

let spots = null;        // { kind: 'extend' } or { kind: 'photo', photo, onPhoto, onModel, threshold }
let spotMarkers = null;
const SPOT_COLOUR = '#0071e3';
const PHOTO_MIN_SPOTS = 4;
const PHOTO_MAX_SPOTS = 12;
const PHOTO_LONG_SIDE = 2400;

function stopSpots() {
  if (!spots) return;
  spots = null;
  if (spotMarkers) spotMarkers.parent?.remove(spotMarkers);
  spotMarkers = null;
  $('tool-bar').hidden = true;
  $('photo-thumb').hidden = true;
  document.body.classList.remove('picking');
}

function addSpotMarker(point) {
  if (!spotMarkers) {
    spotMarkers = new THREE.Group();
    content.add(spotMarkers);
  }
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry((lastSpan || 10) * 0.01, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0x0071e3, depthTest: false }),
  );
  marker.renderOrder = 20;
  marker.position.copy(point);
  spotMarkers.add(marker);
}

function updateSpotBar() {
  if (!spots) return;
  if (spots.kind === 'extend') {
    $('tool-bar-text').textContent = 'Click the flat break where the piece snapped off';
    $('tool-bar-undo').hidden = true;
    return;
  }
  const n = spots.onModel.length;
  $('tool-bar-text').textContent = `Spot ${n + 1} of ${spots.onPhoto.length}: click it on the model`;
  $('tool-bar-undo').hidden = false;
  $('tool-bar-undo').disabled = n === 0;
  drawPhoto($('photo-thumb'), spots.photo, spots.onPhoto, 200, n);
}

$('extend-start').addEventListener('click', () => {
  if (!docId || !content || busy) return;
  exitModes();
  spots = { kind: 'extend' };
  $('tool-bar').hidden = false;
  document.body.classList.add('picking');
  updateSpotBar();
  showTip('extend-start', 'Turn the model so you can see the break, then click the middle of the flat broken surface. Clicking next to an open edge carries the surface on from that edge.');
});

$('tool-bar-cancel').addEventListener('click', stopSpots);
$('tool-bar-undo').addEventListener('click', () => {
  if (spots?.kind !== 'photo' || !spots.onModel.length) return;
  spots.onModel.pop();
  if (spotMarkers?.children.length) spotMarkers.remove(spotMarkers.children.at(-1));
  updateSpotBar();
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && spots && !toolOpen) stopSpots(); });

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!spots || toolOpen || !pointerStart || !content) return;
  if (Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]) > 5) return;
  const point = modelPointAt(e);
  if (!point) {
    showStatus('Click on the model itself.', 'error');
    return;
  }
  addSpotMarker(point);
  if (spots.kind === 'extend') {
    $('tool-bar').hidden = true;
    document.body.classList.remove('picking');
    openTool('extend_break', { point: point.toArray() });
    return;
  }
  spots.onModel.push(point.toArray());
  if (spots.onModel.length < spots.onPhoto.length) {
    updateSpotBar();
    return;
  }
  const round = (v) => Math.round(v * 100) / 100;
  const params = {
    photo_data: spots.photo.data,
    pts2d: spots.onPhoto.flat().map(round).join(','),
    pts3d: spots.onModel.flat().map(round).join(','),
    bg_threshold: spots.threshold,
  };
  stopSpots();
  runAction('photo_repair', params);
});

// ---- photo repair: choose the photo and mark the spots on it

let photoDraft = null;   // { photo: { image, width, height, data }, points: [[x, y], ...] }

// Draw the photo at `width` CSS pixels with a numbered dot on each spot.
// `next` is the spot to click on the model now; it is drawn larger.
function drawPhoto(canvas, photo, points, width, next = -1) {
  const scale = width / photo.width;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(photo.height * scale * ratio);
  canvas.style.width = `${width}px`;
  canvas.hidden = false;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.drawImage(photo.image, 0, 0, width, photo.height * scale);
  const small = width < 300;
  points.forEach(([x, y], i) => {
    const r = (small ? 6 : 10) * (i === next ? 1.5 : 1);
    ctx.beginPath();
    ctx.arc(x * scale, y * scale, r, 0, Math.PI * 2);
    ctx.fillStyle = i === next ? '#d9730d' : SPOT_COLOUR;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.font = `600 ${small ? 9 : 12}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(i + 1), x * scale, y * scale + 0.5);
  });
}

function photoWidth() {
  return Math.min(560, Math.max(240, $('photo-dialog').clientWidth - 48));
}

function updatePhotoDialog() {
  const n = photoDraft ? photoDraft.points.length : 0;
  $('photo-undo').disabled = n === 0;
  $('photo-next').disabled = n < PHOTO_MIN_SPOTS;
  if (!photoDraft) {
    $('photo-canvas').hidden = true;
    $('photo-count').textContent = 'No photo chosen yet.';
    return;
  }
  drawPhoto($('photo-canvas'), photoDraft.photo, photoDraft.points, photoWidth());
  $('photo-count').textContent = n < PHOTO_MIN_SPOTS
    ? `${n} of at least ${PHOTO_MIN_SPOTS} spots marked. Click the photo to add one.`
    : `${n} spots marked. 6 or more gives a better match.`;
}

$('photo-open').addEventListener('click', () => {
  if (!docId || !content || busy) return;
  exitModes();
  photoDraft = null;
  updatePhotoDialog();
  $('photo-dialog').showModal();
});

$('photo-input').addEventListener('change', (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    URL.revokeObjectURL(url);
    // Redraw the photo upright and no bigger than needed. A phone stores a
    // portrait photo sideways with a note to turn it; this bakes the turn in,
    // so the spots clicked here are the spots the server sees.
    const scale = Math.min(1, PHOTO_LONG_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(image.naturalWidth * scale);
    canvas.height = Math.round(image.naturalHeight * scale);
    canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
    const data = canvas.toDataURL('image/jpeg', 0.92).split(',')[1];
    photoDraft = { photo: { image: canvas, width: canvas.width, height: canvas.height, data }, points: [] };
    updatePhotoDialog();
  };
  image.onerror = () => {
    URL.revokeObjectURL(url);
    $('photo-count').textContent = 'That photo could not be opened. Choose a JPEG or PNG file.';
  };
  image.src = url;
});

$('photo-canvas').addEventListener('click', (e) => {
  if (!photoDraft) return;
  if (photoDraft.points.length >= PHOTO_MAX_SPOTS) {
    $('photo-count').textContent = `${PHOTO_MAX_SPOTS} spots is the most MeshRight uses.`;
    return;
  }
  const rect = $('photo-canvas').getBoundingClientRect();
  const scale = photoDraft.photo.width / rect.width;
  photoDraft.points.push([(e.clientX - rect.left) * scale, (e.clientY - rect.top) * scale]);
  updatePhotoDialog();
});

$('photo-undo').addEventListener('click', () => {
  if (!photoDraft) return;
  photoDraft.points.pop();
  updatePhotoDialog();
});

$('photo-dialog').addEventListener('close', () => {
  const apply = $('photo-dialog').returnValue === 'apply';
  $('photo-dialog').returnValue = '';
  const draft = photoDraft;
  photoDraft = null;
  if (!apply || !draft || draft.points.length < PHOTO_MIN_SPOTS || !docId || !content) return;
  const threshold = Math.min(100, Math.max(5, Number($('photo-threshold').value) || 30));
  spots = { kind: 'photo', photo: draft.photo, onPhoto: draft.points, onModel: [], threshold };
  $('tool-bar').hidden = false;
  document.body.classList.add('picking');
  updateSpotBar();
  showTip('photo-spots', 'Now click the same spots on the model, in the order they are numbered on the photo. The orange dot on the small photo is the one to click next.');
});

// ---------------------------------------------------------------- sculpt brushes

let sculpting = false;
let sculptBrush = 'smooth';
let stroke = null;        // points of the stroke being drawn, model coordinates
let strokeLine = null;
const brushRing = new THREE.Mesh(
  new THREE.RingGeometry(0.9, 1, 48),
  new THREE.MeshBasicMaterial({ color: 0x0071e3, transparent: true, opacity: 0.85, depthTest: false, side: THREE.DoubleSide }),
);
brushRing.renderOrder = 30;
brushRing.visible = false;

function brushRadius() {
  // The slider goes from a fine 0.5% of the model's size to a broad 15%.
  return (lastSpan || 100) * (0.005 + 0.145 * Number($('sculpt-size').value) / 100);
}

function startSculpt() {
  if (!docId || !content || busy) return;
  exitModes();
  sculpting = true;
  modelRoot.add(brushRing);
  $('sculpt-bar').hidden = false;
  $('status').hidden = true;
  $('status').textContent = '';
}

function stopSculpt() {
  sculpting = false;
  stroke = null;
  brushRing.visible = false;
  brushRing.parent?.remove(brushRing);
  if (strokeLine) { strokeLine.geometry.dispose(); strokeLine.parent?.remove(strokeLine); strokeLine = null; }
  controls.enabled = true;
  $('sculpt-bar').hidden = true;
}

function placeRing(hit) {
  if (!hit) { brushRing.visible = false; return; }
  const r = brushRadius();
  brushRing.visible = true;
  brushRing.scale.setScalar(r);
  brushRing.position.copy(hit.point).addScaledVector(hit.normal, r * 0.02);
  brushRing.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), hit.normal);
}

function drawStroke() {
  if (strokeLine) { strokeLine.geometry.dispose(); strokeLine.parent?.remove(strokeLine); }
  strokeLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(stroke),
    new THREE.LineBasicMaterial({ color: 0x0071e3, depthTest: false, transparent: true, opacity: 0.6 }),
  );
  strokeLine.renderOrder = 29;
  modelRoot.add(strokeLine);
}

renderer.domElement.addEventListener('pointerdown', (e) => {
  if (!sculpting || busy || e.button !== 0 || !content) return;
  const hit = modelHitAt(e);
  if (!hit) return;  // off the model: drag turns the view as usual
  controls.enabled = false;
  stroke = [hit.point];
  drawStroke();
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (!sculpting || !content) return;
  const hit = modelHitAt(e);
  placeRing(hit);
  if (!stroke || !hit) return;
  if (hit.point.distanceTo(stroke.at(-1)) < brushRadius() / 4 || stroke.length >= 2000) return;
  stroke.push(hit.point);
  drawStroke();
});

window.addEventListener('pointerup', () => {
  if (!sculpting || !stroke) return;
  const points = stroke.map((p) => p.toArray());
  stroke = null;
  controls.enabled = true;
  change('action', {
    action: 'sculpt',
    params: { stroke: points, radius_mm: brushRadius(), brush: sculptBrush, strength: $('sculpt-strength').value },
  }, (s) => s.history?.steps?.[s.history.position - 1]?.receipt || null).then(() => {
    if (strokeLine) { strokeLine.geometry.dispose(); strokeLine.parent?.remove(strokeLine); strokeLine = null; }
  });
});

for (const button of document.querySelectorAll('[data-brush]')) {
  button.addEventListener('click', () => {
    sculptBrush = button.dataset.brush;
    for (const b of document.querySelectorAll('[data-brush]')) b.setAttribute('aria-checked', String(b === button));
  });
}
$('sculpt-start').addEventListener('click', startSculpt);
$('sculpt-done').addEventListener('click', stopSculpt);
document.addEventListener('keydown', (e) => {
  if (!sculpting || e.target.closest?.('input, select, textarea')) return;
  if (e.key === 'Escape') stopSculpt();
  const size = $('sculpt-size');
  if (e.key === '[') size.value = Math.max(0, Number(size.value) - 5);
  if (e.key === ']') size.value = Math.min(100, Number(size.value) + 5);
});

// ---------------------------------------------------------------- combine models

let combineScan = null;   // { id, name }
let combineGroup = null;  // the added model, placed with handles
const handles = new TransformControls(camera, renderer.domElement);
handles.setRotationSnap(THREE.MathUtils.degToRad(15));
handles.addEventListener('dragging-changed', (e) => { controls.enabled = !e.value; });
const combineMaterial = new THREE.MeshStandardMaterial({
  color: 0xf0a04b, roughness: 0.6, flatShading: true, side: THREE.DoubleSide, transparent: true, opacity: 1,
});

async function startCombine(file) {
  if (!docId || !content || busy) return;
  exitModes();
  setBusy(true);
  showStatus(`Opening ${file.name}…`, 'busy');
  try {
    const body = new FormData();
    body.append('file', file);
    const added = await uploadWithProgress(`api/doc/${docId}/add-scan`, body, () => {});
    const res = await fetch(`api/scan/${added.scan_id}/mesh`);
    if (!res.ok) throw new Error('Could not show the added model.');
    const geometry = new STLLoader().parse(await res.arrayBuffer());
    combineScan = { id: added.scan_id, name: added.name };
    showCombined(geometry);
    $('combine-bar').hidden = false;
    $('status').hidden = true;
    showTip('combine', TIPS.combine);
  } catch (err) {
    showStatus(err.message, 'error');
  } finally {
    setBusy(false);
  }
}

// Start with the added model in the middle of the model. Its triangles are
// centred in the group, so the handles sit in its middle and it turns about
// its centre.
let combineCentre = new THREE.Vector3();
function showCombined(geometry) {
  geometry.computeBoundingBox();
  combineCentre = geometry.boundingBox.getCenter(new THREE.Vector3());
  geometry.translate(-combineCentre.x, -combineCentre.y, -combineCentre.z);
  const baseBox = new THREE.Box3().setFromBufferAttribute(currentGeometry.getAttribute('position'));
  combineGroup = new THREE.Group();
  combineGroup.add(new THREE.Mesh(geometry, combineMaterial));
  baseBox.getCenter(combineGroup.position);
  content.add(combineGroup);
  handles.setMode('translate');
  for (const b of document.querySelectorAll('[data-combine-mode]')) b.setAttribute('aria-checked', String(b.dataset.combineMode === 'translate'));
  handles.attach(combineGroup);
  scene.add(handles.getHelper());
  updateCombineLook();
  frameAll();
}

// Frame the model and anything shown beside it.
function frameAll() {
  const both = new THREE.Box3().setFromObject(content);
  const centre = both.getCenter(new THREE.Vector3());
  const span = both.getSize(new THREE.Vector3()).length();
  controls.target.copy(centre);
  camera.position.copy(centre).add(new THREE.Vector3(0.3, 0.6, 1).normalize().multiplyScalar(span * 1.2));
  camera.far = Math.max(camera.far, span * 100);
  camera.updateProjectionMatrix();
  controls.update();
}

function updateCombineLook() {
  // Cutting tools are see-through, so the part they cut is visible.
  combineMaterial.opacity = $('combine-how').value === 'join' ? 1 : 0.55;
  combineMaterial.depthWrite = combineMaterial.opacity === 1;
}

function stopCombine() {
  handles.detach();
  handles.getHelper().parent?.remove(handles.getHelper());
  controls.enabled = true;
  if (combineGroup) {
    combineGroup.children[0].geometry.dispose();
    combineGroup.parent?.remove(combineGroup);
  }
  combineGroup = null;
  combineScan = null;
  $('combine-bar').hidden = true;
}

function setCombineMode(mode) {
  if (!combineGroup) return;
  handles.setMode(mode);
  for (const b of document.querySelectorAll('[data-combine-mode]')) b.setAttribute('aria-checked', String(b.dataset.combineMode === mode));
}

for (const button of document.querySelectorAll('[data-combine-mode]')) {
  button.addEventListener('click', () => setCombineMode(button.dataset.combineMode));
}
$('combine-how').addEventListener('change', updateCombineLook);
$('combine-input').addEventListener('change', (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (file) startCombine(file);
});
$('combine-cancel').addEventListener('click', stopCombine);
$('combine-do').addEventListener('click', () => {
  combineGroup.updateMatrix();
  const placement = combineGroup.matrix.clone()
    .multiply(new THREE.Matrix4().makeTranslation(-combineCentre.x, -combineCentre.y, -combineCentre.z));
  const params = { scan: combineScan.id, placement: placement.toArray(), how: $('combine-how').value };
  stopCombine();
  runAction('combine_models', params);
});
document.addEventListener('keydown', (e) => {
  if (!combineScan || e.target.closest?.('input, select, textarea')) return;
  if (e.key === 'Escape') stopCombine();
  const mode = { g: 'translate', r: 'rotate', s: 'scale' }[e.key.toLowerCase()];
  if (mode && !e.metaKey && !e.ctrlKey) setCombineMode(mode);
});

// ---------------------------------------------------------------- cleanup sheet

// Plan steps the user can switch off, and the cleanup option each one maps to.
const PLAN_OPTIONS = {
  remove_debris: 'remove_loose_pieces',
  fill_holes: 'fill',
  fix_crossing: 'fix_crossing',
  reduce: 'reduce',
  close_open_edge: 'close_open_edge',
};

// Repair preset: remembered in this browser for next time.
let cleanupPreset = 'balanced';
try { cleanupPreset = localStorage.getItem('meshright.preset') || 'balanced'; } catch { /* default */ }

function showPreset() {
  for (const b of document.querySelectorAll('#cleanup-preset [data-preset]')) {
    b.setAttribute('aria-checked', String(b.dataset.preset === cleanupPreset));
  }
}

let planRequest = 0;
async function loadPlan() {
  const ask = ++planRequest;
  $('plan-steps').replaceChildren();
  $('plan-intro').textContent = 'Checking what needs doing…';
  $('cleanup-apply').disabled = true;
  try {
    const plan = await request(`api/doc/${docId}/cleanup-plan?preset=${cleanupPreset}`);
    if (ask === planRequest) renderPlan(plan);
  } catch (err) {
    if (ask === planRequest) $('plan-intro').textContent = err.message;
  }
}

async function openCleanup() {
  if (!docId || busy) return;
  showPreset();
  $('cleanup-dialog').showModal();
  loadPlan();
}

for (const button of document.querySelectorAll('#cleanup-preset [data-preset]')) {
  button.addEventListener('click', () => {
    cleanupPreset = button.dataset.preset;
    try { localStorage.setItem('meshright.preset', cleanupPreset); } catch { /* not saved */ }
    showPreset();
    loadPlan();
  });
}

function renderPlan(plan) {
  const list = $('plan-steps');
  list.replaceChildren();
  const doable = plan.steps.filter((s) => s.checked !== false);
  const issues = lastState?.issues || [];
  const openSurface = issues.some((i) => (i.fixes || []).some((f) => f.action === 'thicken'));
  const units = issues.find((i) => i.code === 'tiny_model' || i.code === 'huge_model');
  let intro = doable.length
    ? 'This is what will change. Untick anything you want to keep as it is.'
    : openSurface
      ? 'Nothing here for Clean up. This is an open surface with no back, so there is no hole to fill. Use Give it thickness instead.'
      : 'Nothing to clean up. The surface already looks tidy.';
  if (issues.some((i) => i.code === 'scan_table')) intro = 'The scan table is still attached, and Clean up does not take it off. Cancel and press Make it printable, which does. ' + intro;
  // Sizes below are in the file's units; at the wrong scale they mislead.
  if (units && doable.length) intro = `${units.title}, so the sizes below are probably wrong. Fix the size first (the buttons on the card), then clean up. ` + intro;
  $('plan-intro').textContent = intro;
  for (const step of plan.steps) {
    const li = document.createElement('li');
    const option = PLAN_OPTIONS[step.key];
    if (option) {
      const label = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = step.checked !== false;
      box.dataset.option = option;
      label.append(box, document.createTextNode(step.text));
      li.append(label);
    } else {
      const mark = document.createElement('span');
      mark.className = 'done-mark';
      mark.textContent = '✓';
      li.append(mark, document.createTextNode(step.text));
    }
    list.append(li);
  }
  $('cleanup-apply').disabled = plan.steps.length === 0;
}

$('cleanup-dialog').addEventListener('close', () => {
  const choice = $('cleanup-dialog').returnValue;
  $('cleanup-dialog').returnValue = '';
  if (choice === 'apply') {
    const params = { preset: cleanupPreset };
    for (const box of document.querySelectorAll('#plan-steps input[data-option]')) {
      params[box.dataset.option] = box.checked;
    }
    runAction('cleanup', params);
  } else if (choice === 'solid') {
    runAction('make_solid', {});
  }
});

const undo = () => change('undo', null, () => 'Undone');
const redo = () => change('redo', null, () => 'Redone');

let currentLoad = 0;

let lastFailedFile = null;  // the last file that would not open, offered to "Report a problem"
async function openFile(file) {
  if (!file) return;
  const loadId = ++currentLoad;
  lastFailedFile = null;
  exitModes();
  showPanel('panel-busy');
  const busyText = $('busy-text');
  const mb = file.size / 1024 / 1024;
  // Very big scans need a lot of memory: say so, and point at Cancel.
  const slowNote = mb > 500
    ? ` This is a very big file (${fmt(mb, 0)} MB). It can take a few minutes and needs a lot of memory; if your computer slows down, press Cancel.`
    : mb > 200 ? ` This is a big file (${fmt(mb, 0)} MB), so it can take a minute or two.` : '';

  try {
    const body = new FormData();
    body.append('file', file);
    const state = await uploadWithProgress('api/open', body, (share) => {
      busyText.textContent = share < 1 ? `Opening… ${Math.round(share * 100)}%${slowNote}` : `Checking your model…${slowNote}`;
    });
    if (loadId !== currentLoad) return;  // a newer file was opened meanwhile
    const previous = docId;
    docId = state.doc_id;
    try {
      await showState(state, { keepView: false });
    } catch (err) {
      // Could not show it: close it on the server and go back to what was open.
      fetch(`api/doc/${state.doc_id}`, { method: 'DELETE' }).catch(() => {});
      docId = previous;
      throw err;
    }
    addTab(state.doc_id, state.name);
    $('drop-hint').hidden = true;
    document.body.classList.add('has-model');
    if (state.notice) showStatus(state.notice);
  } catch (err) {
    if (err.cancelled) return;
    if (loadId === currentLoad) { lastFailedFile = file; showError(err.message); }
  }
}

// Stop opening a file: back to the model that was open, or the start screen.
$('open-cancel').addEventListener('click', () => {
  currentLoad++;  // any late answer for the cancelled file is ignored
  currentUpload?.abort();
  if (docId) showPanel('panel-report');
  else {
    showPanel('panel-empty');
    $('drop-hint').hidden = false;
  }
  showStatus('Stopped opening the file.');
});

// ---------------------------------------------------------------- several models open

const MAX_TABS = 4;  // the same as the server keeps in memory
let openDocs = [];   // { id, name }, oldest first

function renderTabs() {
  const nav = $('doc-tabs');
  nav.replaceChildren();
  for (const doc of openDocs) {
    const tab = document.createElement('div');
    tab.className = 'doc-tab' + (doc.id === docId ? ' active' : '');
    tab.title = doc.name;
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = doc.name;
    const close = document.createElement('button');
    close.type = 'button';
    close.textContent = '×';
    close.setAttribute('aria-label', `Close ${doc.name}`);
    close.addEventListener('click', (e) => { e.stopPropagation(); closeTab(doc.id); });
    tab.append(name, close);
    tab.addEventListener('click', () => switchTo(doc.id));
    nav.append(tab);
  }
  // Like Safari: the tabs only show once there is more than one.
  nav.hidden = openDocs.length < 2;
}

function addTab(id, name) {
  openDocs = openDocs.filter((d) => d.id !== id);
  openDocs.push({ id, name });
  while (openDocs.length > MAX_TABS) {
    const oldest = openDocs.shift();
    fetch(`api/doc/${oldest.id}`, { method: 'DELETE' }).catch(() => {});
    showStatus(`Closed ${oldest.name} to make room: up to ${MAX_TABS} models can be open at once.`);
  }
  renderTabs();
}

async function switchTo(id) {
  if (id === docId || busy) return;
  exitModes();
  const loadId = ++currentLoad;
  try {
    const state = await request(`api/doc/${id}/state`);
    if (loadId !== currentLoad) return;
    docId = id;
    renderTabs();
    await showState(state, { keepView: false });
  } catch (err) {
    openDocs = openDocs.filter((d) => d.id !== id);
    renderTabs();
    showStatus(err.message, 'error');
  }
}

async function closeTab(id) {
  if (busy) return;
  fetch(`api/doc/${id}`, { method: 'DELETE' }).catch(() => {});
  const index = openDocs.findIndex((d) => d.id === id);
  openDocs = openDocs.filter((d) => d.id !== id);
  if (id !== docId) { renderTabs(); return; }
  const next = openDocs[Math.min(index, openDocs.length - 1)];
  if (next) {
    docId = null;
    await switchTo(next.id);
    // If that one could not be shown, try the others before giving up.
    while (!docId && openDocs.length) await switchTo(openDocs[0].id);
    if (docId) return;
  }
  // Nothing left open: back to the start screen.
  exitModes();
  docId = null;
  clearModel();
  applyCoin();  // no model: the coin goes too
  $('drop-hint').hidden = false;
  document.body.classList.remove('has-model');
  lastState = null;
  for (const fn of stateListeners) fn(null);
  showPanel('panel-empty');
  $('undo').disabled = true;
  $('redo').disabled = true;
  renderTabs();
}

async function saveProject() {
  $('export-menu').open = false;
  if (!docId) {
    showStatus('Open a model first.', 'error');
    return;
  }
  showStatus('Saving the project…', 'busy');
  try {
    await download(`api/doc/${docId}/project`, 'model.meshright');
    showStatus('Project saved. Open the .meshright file later to carry on.');
  } catch (err) {
    showStatus(err.message, 'error');
  }
}

async function exportAs(format) {
  $('export-menu').open = false;
  if (!docId) {
    showStatus('Open a model first.', 'error');
    return;
  }
  showStatus(`Saving as ${format.toUpperCase()}…`, 'busy');
  try {
    await download(`api/doc/${docId}/export?format=${format}`, `model-meshright.${format}`);
    showStatus(`Saved as ${format.toUpperCase()}. Check your Downloads folder.`);
  } catch (err) {
    showStatus(err.message, 'error');
  }
}

// Save for CAD. The server redraws the part on a copy and says how well it
// matches; a worker then writes the STEP file, so the page never freezes.
function writeStep(recipe) {
  return new Promise((resolve, reject) => {
    const worker = new Worker('step_worker.js', { type: 'module' });
    const done = (settle, value) => { worker.terminate(); settle(value); };
    worker.onmessage = ({ data }) => (data.error ? done(reject, new Error(data.error)) : done(resolve, data.text));
    worker.onerror = () => done(reject, new Error('The CAD file could not be written in this browser. Try Chrome, Edge or Firefox, up to date.'));
    worker.postMessage(recipe);
  });
}

async function exportStep() {
  $('export-menu').open = false;
  if (busy) return;
  if (!docId) {
    showStatus('Open a model first.', 'error');
    return;
  }
  const forDoc = docId;
  exitModes();
  setBusy(true);
  showStatus('Redrawing your part for CAD…', 'busy');
  startProgress(forDoc);
  try {
    const made = await request(`api/doc/${forDoc}/cad-file`, { method: 'POST' });
    stopProgress();
    if (forDoc !== docId) return;
    if (!made.recipe) {
      showStatus(made.text);
      return;
    }
    if (made.verdict !== 'reliable') {
      $('step-text').textContent = made.text;
      $('step-dialog').returnValue = '';
      $('step-dialog').showModal();
      await new Promise((closed) => { $('step-dialog').addEventListener('close', closed, { once: true }); });
      if ($('step-dialog').returnValue !== 'apply') {
        showStatus('Not saved. Your model is unchanged.');
        return;
      }
    }
    showStatus('Writing the CAD file…', 'busy');
    const text = await writeStep(made.recipe);
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([text], { type: 'model/step' }));
    link.download = made.filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    showStatus(`Saved as STEP. Check your Downloads folder.${made.verdict === 'reliable' ? ` ${made.text}` : ''}`);
  } catch (err) {
    showStatus(err.message, err.status === 409 ? 'info' : 'error');
  } finally {
    stopProgress();
    setBusy(false);
  }
}

async function exportColours(count) {
  showStatus('Grouping the colours…', 'busy');
  try {
    const res = await download(`api/doc/${docId}/export-colours?colours=${count}`, 'model-meshright-colours.3mf');
    let colours = [];
    try { colours = JSON.parse(res.headers.get('x-colours') || '[]'); } catch { colours = []; }
    const list = colours.map((c) => `${c.colour} (${Math.round(c.share * 100)}%)`).join(', ');
    showStatus(`Saved with ${colours.length} colours: ${list}. In the slicer, give each one a filament.`);
  } catch (err) {
    showStatus(err.message, 'error');
  }
}

// ---------------------------------------------------------------- controls

function openFiles(files) {
  const list = [...files];
  if (list.length > 1) openBatch(list);
  else if (list.length === 1) openFile(list[0]);
}

$('file-input').addEventListener('change', (e) => {
  openFiles(e.target.files);
  e.target.value = '';
});

for (const type of ['dragenter', 'dragover']) {
  viewerEl.addEventListener(type, (e) => { e.preventDefault(); viewerEl.classList.add('dragging'); });
}
for (const type of ['dragleave', 'drop']) {
  viewerEl.addEventListener(type, (e) => { e.preventDefault(); viewerEl.classList.remove('dragging'); });
}
viewerEl.addEventListener('drop', (e) => openFiles(e.dataTransfer.files));

// ---------------------------------------------------------------- batch

let batchFiles = [];
let batchId = null;

function openBatch(files) {
  batchFiles = files;
  batchId = null;
  $('batch-title').textContent = `Fix ${files.length} files`;
  $('batch-intro').textContent = 'Each file gets the same fixes. You get the fixed files back in one zip, with a short report.';
  $('batch-options').hidden = false;
  $('batch-results').hidden = true;
  $('batch-run').hidden = false;
  $('batch-run').disabled = false;
  $('batch-download').hidden = true;
  $('batch-cancel').textContent = 'Cancel';
  $('batch-fit').disabled = !printerChosen;
  $('batch-dialog').showModal();
}

$('batch-run').addEventListener('click', async () => {
  const options = { format: $('batch-format').value, preset: $('batch-preset').value };
  for (const box of document.querySelectorAll('#batch-options [data-option]')) options[box.dataset.option] = box.checked && !box.disabled;
  const body = new FormData();
  for (const file of batchFiles) body.append('files', file);
  body.append('options', JSON.stringify(options));
  $('batch-run').disabled = true;
  $('batch-intro').textContent = `Fixing ${batchFiles.length} files… Big scans can take a minute.`;
  try {
    const data = await request('api/batch', { method: 'POST', body });
    batchId = data.batch_id;
    showBatchResults(data.results);
  } catch (err) {
    $('batch-intro').textContent = err.message;
    $('batch-run').disabled = false;
  }
});

function showBatchResults(results) {
  const ready = results.filter((r) => r.ready).length;
  $('batch-intro').textContent = `${ready} of ${results.length} files are ready to print.`;
  $('batch-options').hidden = true;
  const list = $('batch-results');
  list.replaceChildren();
  for (const r of results) {
    const li = document.createElement('li');
    const clean = r.ok && r.ready && r.problems_left.length === 0;
    li.className = !r.ok ? 'failed' : clean ? '' : 'attention';
    const mark = document.createElement('span');
    mark.className = 'mark';
    mark.textContent = clean ? '✓' : '!';
    const text = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = r.name;
    const detail = document.createElement('small');
    detail.textContent = !r.ok
      ? r.error
      : `Score ${r.score_before} → ${r.score_after}` + (r.problems_left.length ? `. Still: ${r.problems_left.join(', ')}` : '');
    text.append(name, detail);
    li.append(mark, text);
    list.append(li);
  }
  list.hidden = false;
  $('batch-run').hidden = true;
  $('batch-download').hidden = !results.some((r) => r.ok);
  $('batch-cancel').textContent = 'Done';
}

$('batch-download').addEventListener('click', () => {
  if (!batchId) return;
  const link = document.createElement('a');
  link.href = `api/batch/${batchId}`;
  link.download = 'meshright-fixed.zip';
  document.body.append(link);
  link.click();
  link.remove();
});

$('undo').addEventListener('click', undo);
$('redo').addEventListener('click', redo);
$('revert').addEventListener('click', () => change('revert', null, () => 'Back to the original file'));

$('save-project').addEventListener('click', saveProject);
$('export-step').addEventListener('click', exportStep);
$('export-colours').addEventListener('click', () => {
  $('export-menu').open = false;
  if (!docId || busy) return;
  $('colours-dialog').showModal();
});
$('colours-dialog').addEventListener('close', () => {
  if ($('colours-dialog').returnValue === 'apply') {
    exportColours(Math.min(8, Math.max(2, Math.round(Number($('colours-count').value) || 4))));
  }
  $('colours-dialog').returnValue = '';
});
for (const button of document.querySelectorAll('#export-menu [data-format]')) {
  button.addEventListener('click', () => exportAs(button.dataset.format));
}
document.addEventListener('click', (e) => {
  for (const id of ['export-menu', 'open-menu']) if (!$(id).contains(e.target)) $(id).open = false;
});
$('open-file').addEventListener('click', () => { $('open-menu').open = false; $('file-input').click(); });
$('close-model').addEventListener('click', () => { $('open-menu').open = false; if (docId) closeTab(docId); });
stateListeners.push((state) => { $('close-model').hidden = !state; });

for (const button of document.querySelectorAll('#panel-report [data-action]')) {
  button.addEventListener('click', () => {
    const { action, axis } = button.dataset;
    runAction(action, axis ? { axis } : {});
  });
}

// Spin / Tip / Roll picks the axis; the two arrows turn 90° either way.
let turnAxis = 'z';
const axisButtons = document.querySelectorAll('.segmented [data-axis]');
for (const button of axisButtons) {
  button.addEventListener('click', () => {
    turnAxis = button.dataset.axis;
    for (const b of axisButtons) b.setAttribute('aria-checked', String(b === button));
  });
}
for (const button of document.querySelectorAll('[data-turn]')) {
  button.addEventListener('click', () => runAction('rotate', { axis: turnAxis, degrees: Number(button.dataset.turn) }));
}

$('size-form').addEventListener('submit', (e) => e.preventDefault());
for (const input of document.querySelectorAll('#size-form input[type=number]')) {
  input.addEventListener('change', () => {
    const value = Number(input.value);
    if (!(value > 0)) {
      showStatus('Please type a size above 0 mm.', 'error');
      return;
    }
    runAction('resize', { axis: input.dataset.axis, size_mm: value });
  });
}

// Each size slider works in steps of doubling: the middle is the size now, the ends a
// quarter and four times. The box shows the new size while dragging; letting go applies it.
for (const slide of document.querySelectorAll('.size-slide')) {
  const input = $(`size-${slide.dataset.axis}`);
  let start = null;
  slide.addEventListener('input', () => {
    if (start === null) start = Number(input.value);
    if (start > 0) input.value = Number((start * 2 ** Number(slide.value)).toFixed(2));
  });
  slide.addEventListener('change', () => {
    const size = Number(input.value);
    const changed = start > 0 && Math.abs(size - start) > 1e-9;
    start = null;
    slide.value = '0';
    if (changed && docId && !busy) runAction('resize', { axis: slide.dataset.axis, size_mm: size });
    else if (lastState) input.value = Number(lastState.stats.size_mm['xyz'.indexOf(slide.dataset.axis)].toFixed(2));
  });
}

// ---------------------------------------------------------------- help: samples and first-time tips

async function loadSamples() {
  try {
    const list = await (await fetch('api/samples')).json();
    const holder = $('samples').querySelector('.sample-list');
    const menu = $('open-samples');
    if (list.length) menu.append(Object.assign(document.createElement('p'), { textContent: 'Samples to try' }));
    for (const item of list) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'soft';
      button.textContent = item.name.replace(/_/g, ' ').replace(/\.stl$/, '').replace(/^./, (c) => c.toUpperCase());
      button.title = item.about;
      button.addEventListener('click', async () => {
        if (busy) return;
        try {
          const res = await fetch(`api/samples/${item.id}`);
          if (!res.ok) throw new Error('not made');
          openFile(new File([await res.blob()], item.name, { type: 'model/stl' }));
          showTip(`sample-${item.id}`, item.about);
        } catch {
          showStatus('Could not make that sample. Is MeshRight still running?', 'error');
        }
      });
      holder.append(button);
      // The same samples in the Open menu, so they can be reached with a model open.
      const entry = document.createElement('button');
      entry.type = 'button';
      entry.setAttribute('role', 'menuitem');
      entry.append(button.textContent, Object.assign(document.createElement('small'), { textContent: item.about }));
      entry.addEventListener('click', () => { $('open-menu').open = false; button.click(); });
      menu.append(entry);
    }
    $('samples').hidden = list.length === 0;
    menu.hidden = list.length === 0;
  } catch {
    // Samples are optional; the app works without them.
  }
}
loadSamples();

// A short tip the first time each tool is used. Remembered in this browser
// only; if storage is blocked, tips simply show again.
const TIPS = {
  'erase-start': 'Draw a loop around what to erase. "Facing me only" leaves the far side alone. Undo brings anything back.',
  'part-start': 'Draw a loop round the area the new part should cover, for example where a grip or pad will sit. Turn the view first so that area faces you.',
  'piece-start': 'Click any loose piece to erase it, for example a stand or crumbs a scanner picked up.',
  'cut-start': 'Across splits top from bottom; Left–right and Front–back cut the other ways. Slide to place the cut. Pins keep the parts lined up when you glue them, and Numbers engraves 1, 2 on the cut faces so you know which goes where.',
  'hole-start': 'Click where the hole should start. Depth 0 goes all the way through.',
  'measure-start': 'Click two points. If you know the real distance, type it and MeshRight resizes the model to match.',
  'sculpt-start': 'Drag across the model to brush it. Drag off the model to turn the view. [ and ] change the brush size; each stroke can be undone.',
  'combine': 'Drag the arrows to move, or press R to turn and S to resize. "Cut it away" removes its shape from your model.',
  'merge': 'Click a spot on the blue model, then the same spot on the orange scan. Three pairs is enough; more gives a better fit.',
  'up-open': 'Scans often come in lying on their side. Pick the view that looks upright; the model turns to match.',
  'pick-start': 'Click three or more spots that should touch the bed, for example the soles of the feet. The model turns so they lie flat.',
  'best-open': 'MeshRight tries the model in many positions and ranks them by how much support it needs and how steady it stands.',
  'thick-open': 'For flat scans or single surfaces with no inside, like a face mask. Adds a back so the slicer sees a solid.',
  'solid-open': 'Rebuilds the model as one sealed solid. Use it when Clean up cannot close every hole. Fine details soften a little.',
  'make-solid': 'Rebuilds the model as one sealed solid. Use it when Clean up cannot close every hole. Fine details soften a little.',
  'walls-check': 'Shows walls thinner than your nozzle can print in red. Thin walls break or vanish in the slicer.',
  'hollow-open': 'For resin printers: hollows the inside to save resin, and adds drain holes so liquid resin can escape.',
  'bust-open': 'Cuts a scanned person at the neck or chest and adds a flat base, so it stands on a shelf.',
  'cleanup-apply': 'Fills holes, removes stray bits, fixes inside-out triangles and trims extra detail. Each step can be undone.',
  'revert': 'Goes back to the file as you opened it. This can be undone too.',
};

function seenTips() {
  try { return JSON.parse(localStorage.getItem('meshright.tips') || '[]'); } catch { return []; }
}

function showTip(key, text) {
  const seen = seenTips();
  if (seen.includes(key)) return;
  $('tip-text').textContent = text;
  $('tip').hidden = false;
  try { localStorage.setItem('meshright.tips', JSON.stringify([...seen, key])); } catch { /* not saved */ }
}

$('tip-close').addEventListener('click', () => { $('tip').hidden = true; });
for (const [id, text] of Object.entries(TIPS)) {
  const button = $(id);
  if (button) button.addEventListener('click', () => { if (docId) showTip(id, text); });
}

// ---------------------------------------------------------------- updates

const DAY_MS = 24 * 60 * 60 * 1000;

function readStore(key, fallback) {
  try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; }
}
function writeStore(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* not saved */ }
}

function showUpdate(result) {
  const link = $('update-link');
  if (result?.newer) {
    link.href = result.url;
    link.textContent = `MeshRight ${result.latest} is out`;
    link.hidden = false;
    $('update-text').textContent = `· version ${result.latest} is available`;
  } else {
    link.hidden = true;
  }
}

async function checkUpdates({ quiet }) {
  if (!quiet) $('update-text').textContent = '· checking…';
  try {
    const result = await request('api/updates');
    if (result.error) throw new Error(result.error);
    writeStore('meshright.update', { at: Date.now(), result });
    showUpdate(result);
    if (!quiet && !result.newer) $('update-text').textContent = '· you have the latest version';
  } catch (err) {
    if (!quiet) $('update-text').textContent = `· ${err.message}`;
  }
}

(async () => {
  let version = '';
  try {
    version = (await (await fetch('api/health')).json()).version;
    $('app-version').textContent = version;
  } catch { /* shown blank */ }
  const auto = readStore('meshright.updateAuto', true);
  $('update-auto').checked = auto;
  const last = readStore('meshright.update', null);
  if (!auto) return;
  // A saved answer counts for a day, unless MeshRight was updated since.
  if (last && Date.now() - last.at < DAY_MS && last.result?.current === version) showUpdate(last.result);
  else checkUpdates({ quiet: true });
})();

$('update-auto').addEventListener('change', (e) => {
  writeStore('meshright.updateAuto', e.target.checked);
  if (!e.target.checked) $('update-link').hidden = true;
});
$('update-check').addEventListener('click', () => checkUpdates({ quiet: false }));

// ---------------------------------------------------------------- keyboard shortcuts

const isMac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
if (isMac) for (const k of document.querySelectorAll('kbd[data-mod]')) k.textContent = '⌘';
$('undo').title = `Undo (${isMac ? '⌘' : 'Ctrl+'}Z)`;
$('redo').title = `Redo (${isMac ? '⌘' : 'Ctrl+'}Y)`;

function openHelp() {
  if (!$('help-dialog').open) $('help-dialog').showModal();
}
$('help-open').addEventListener('click', openHelp);

function flip(id) {
  const box = $(id);
  if (box.closest('[hidden]')) return;
  box.checked = !box.checked;
  box.dispatchEvent(new Event('change', { bubbles: true }));
}

// A tool bar or a sheet is showing: letter keys belong to it.
function toolActive() {
  return document.querySelector('.pill-bar.top:not([hidden])') || document.querySelector('dialog[open]');
}

document.addEventListener('keydown', (e) => {
  if (e.target.closest?.('input, textarea, select')) return;
  const key = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) {
    if (e.altKey) return;
    if (key === 'z' && !e.shiftKey) { e.preventDefault(); undo(); }
    else if (key === 'y' || (key === 'z' && e.shiftKey)) { e.preventDefault(); redo(); }
    else if (key === 'o' && !busy) { e.preventDefault(); $('file-input').click(); }
    else if (key === 'e' && docId) { e.preventDefault(); $('export-menu').open = true; $('export-menu').querySelector('[data-format]').focus(); }
    else if (key === 's' && docId) { e.preventDefault(); $('save-project').click(); }
    return;
  }
  if (e.altKey) return;
  if (e.key === '?') { e.preventDefault(); openHelp(); return; }
  if (e.key === 'Escape') { if (docId) exitModes(); return; }
  if (!docId || toolActive()) return;
  if (key === 'f') $('reset-view').click();
  else if (key === 'w') flip('toggle-wireframe');
  else if (key === 'p') flip('toggle-problems');
  else if (key === 'o') flip('toggle-overhang');
  else if (key === 'q') flip('toggle-rough');
  else if (key === 'c') flip('toggle-cut');
  else if (key === 'm' && !busy) $('measure-start').click();
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && (measuring || holing)) exitModes();
});

// Tips for the small buttons that change the model straight away.
const ACTION_TIPS = {
  place_on_bed: 'Puts the model flat on the bed and in the middle, the way it will print.',
  mirror: 'Flips the model left to right, for example to make a left hand from a right one.',
};
for (const button of document.querySelectorAll('[data-action]')) {
  const text = ACTION_TIPS[button.dataset.action];
  if (text) button.addEventListener('click', () => { if (docId) showTip(`action-${button.dataset.action}`, text); });
}

// ---------------------------------------------------------------- Ask AI
// Optional: the user connects their own AI service. The AI sees the check
// report only, and its suggested steps run through the normal actions, so
// each one shows in the history and can be undone.

let aiInfo = null;
let aiSteps = [];

function aiShowError(id, message) {
  $(id).textContent = message || '';
  $(id).hidden = !message;
}

async function loadAi() {
  aiInfo = await request('api/assistant');
  return aiInfo;
}

function fillAiSettings(providerId) {
  const info = aiInfo;
  const select = $('ai-provider');
  if (!select.options.length) {
    for (const [id, p] of Object.entries(info.providers)) select.append(new Option(p.label, id));
  }
  const saved = info.config;
  const id = providerId || (saved && saved.provider) || 'openai';
  const preset = info.providers[id];
  select.value = id;
  const same = saved && saved.provider === id;
  $('ai-model').value = same ? saved.model : preset.model;
  $('ai-base').value = same ? saved.base_url : preset.base_url;
  $('ai-key').value = '';
  $('ai-key').placeholder = same && saved.has_key ? `Saved (${saved.key_hint || 'hidden'}). Leave empty to keep it.` : (preset.key ? 'Paste your key' : 'Not needed for most local programs');
  $('ai-key-note').textContent = preset.key ? '' : '(optional)';
  aiShowError('ai-settings-error', '');
  $('ai-test-result').hidden = true;
}

async function openAiSettings() {
  try {
    await loadAi();
  } catch (err) {
    showStatus(err.message, 'error');
    return;
  }
  fillAiSettings();
  if (!$('ai-settings-dialog').open) $('ai-settings-dialog').showModal();
}

async function saveAi() {
  aiShowError('ai-settings-error', '');
  try {
    aiInfo = await request('api/assistant', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        provider: $('ai-provider').value,
        model: $('ai-model').value.trim(),
        base_url: $('ai-base').value.trim(),
        api_key: $('ai-key').value.trim(),
      }),
    });
    $('ai-key').value = '';
    fillAiSettings();
    return true;
  } catch (err) {
    aiShowError('ai-settings-error', err.message);
    return false;
  }
}

$('ai-provider').addEventListener('change', () => fillAiSettings($('ai-provider').value));
$('ai-save').addEventListener('click', async () => {
  if (await saveAi()) {
    $('ai-settings-dialog').close();
    showStatus('AI connected. Ask it anything about your model.');
    openAi();
  }
});
$('ai-test').addEventListener('click', async () => {
  if (!(await saveAi())) return;
  $('ai-test-result').hidden = false;
  $('ai-test-result').textContent = 'Testing…';
  try {
    const result = await request('api/assistant/test', { method: 'POST' });
    $('ai-test-result').textContent = result.message;
  } catch (err) {
    $('ai-test-result').hidden = true;
    aiShowError('ai-settings-error', err.message);
  }
});
$('ai-forget').addEventListener('click', async () => {
  try {
    aiInfo = await request('api/assistant', { method: 'DELETE' });
    fillAiSettings();
    showStatus('AI settings and key removed from this computer.');
  } catch (err) {
    aiShowError('ai-settings-error', err.message);
  }
});

async function openAi() {
  try {
    await loadAi();
  } catch (err) {
    showStatus(err.message, 'error');
    return;
  }
  if (!aiInfo.connected) {
    openAiSettings();
    return;
  }
  const c = aiInfo.config;
  $('ai-using').textContent = `Using ${aiInfo.providers[c.provider].label}, model ${c.model}.`;
  aiShowError('ai-error', docId ? '' : 'Open a model first, then ask about it.');
  if (!$('ai-dialog').open) $('ai-dialog').showModal();
  $('ai-question').focus();
}

function showAiAnswer(answer) {
  aiSteps = answer.steps || [];
  $('ai-reply').textContent = answer.reply || '';
  const list = $('ai-steps');
  list.replaceChildren();
  aiSteps.forEach((step, i) => {
    const item = document.createElement('li');
    const label = document.createElement('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = true;
    box.dataset.index = String(i);
    const text = document.createElement('span');
    const settingsText = Object.entries(step.params).map(([k, v]) => `${k.replaceAll('_', ' ')}: ${v}`).join(', ');
    text.textContent = step.title + (settingsText ? ` (${settingsText})` : '');
    if (step.why) {
      const why = document.createElement('small');
      why.textContent = step.why;
      text.append(why);
    }
    label.append(box, text);
    item.append(label);
    list.append(item);
  });
  const dropped = answer.dropped || [];
  $('ai-dropped').textContent = dropped.join(' ');
  $('ai-dropped').hidden = !dropped.length;
  $('ai-apply').hidden = !aiSteps.length;
  $('ai-answer').hidden = false;
}

$('ai-open').addEventListener('click', openAi);
$('ai-settings-open').addEventListener('click', () => { $('ai-dialog').close(); openAiSettings(); });
$('ai-ask').addEventListener('click', async () => {
  aiShowError('ai-error', '');
  if (!docId) { aiShowError('ai-error', 'Open a model first, then ask about it.'); return; }
  const question = $('ai-question').value.trim();
  if (!question) { aiShowError('ai-error', 'Type a question first.'); return; }
  $('ai-ask').disabled = true;
  $('ai-ask').textContent = 'Thinking…';
  try {
    showAiAnswer(await request(`api/doc/${docId}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    }));
  } catch (err) {
    aiShowError('ai-error', err.message);
  } finally {
    $('ai-ask').disabled = false;
    $('ai-ask').textContent = 'Ask';
  }
});
$('ai-question').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('ai-ask').click(); }
});
$('ai-apply').addEventListener('click', async () => {
  if (!docId || busy) return;
  const chosen = [...$('ai-steps').querySelectorAll('input:checked')].map((b) => aiSteps[Number(b.dataset.index)]);
  if (!chosen.length) { aiShowError('ai-error', 'Tick at least one step.'); return; }
  $('ai-dialog').close();
  const forDoc = docId;
  exitModes();
  setBusy(true);
  let done = 0;
  try {
    for (const step of chosen) {
      showStatus(`Step ${done + 1} of ${chosen.length}: ${step.title}…`, 'busy');
      const state = await request(`api/doc/${forDoc}/action`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: step.action, params: step.params }),
      });
      done += 1;
      if (forDoc === docId) await showState(state, { keepView: true });
    }
    showStatus(`Done: ${done} step${done === 1 ? '' : 's'} applied. Press Undo to take any back.`);
  } catch (err) {
    showStatus(`Stopped after ${done} of ${chosen.length} steps. ${err.message}`, 'error');
  } finally {
    setBusy(false);
  }
});

// ---------------------------------------------------------------- shared with ui.js
// The guided card, tool rail, view cube and report dialog live in ui.js and
// drive the same functions as the panel. `let` bindings stay live.

export {
  THREE, $, camera, controls, modelRoot, renderer, homeView, resetView,
  docId, busy, lastState, stateListeners, errorLog, lastFailedFile,
  printer, printerChosen, preferredSlicer, sendToSlicer, exportAs, runAction,
  openCleanup, makePrintable, openUp, openPrinter, openFile, exitModes, toolActive,
  showStatus, showTip, fmt, readStore, writeStore, FIX_CODES, STAND_CODES,
  undo, redo,
};
