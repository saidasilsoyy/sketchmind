"use strict";

const GRID_SIZE = 32;
const STORAGE_KEY = "sketchmind_v5";
const VECTOR_KEYS = ["raw", "vector", "hog"];
const DEFAULT_CLASSES = ["Circle", "Triangle", "Square", "Star", "Heart", "Arrow"];
const TRASH_ICON = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/></svg>`;

const byId = (id) => document.getElementById(id);

function createEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

const drawCanvas = byId("drawCanvas");
const previewCanvas = byId("previewCanvas");
const barsContainer = byId("barsContainer");
const galleryGrid = byId("galleryGrid");
const newClassInput = byId("newClassInput");
const addClassBtn = byId("addClassBtn");
const teachBtn = byId("teachBtn");

const ctx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCtx = previewCanvas.getContext("2d");

const smallCanvas = createEl("canvas");
smallCanvas.width = GRID_SIZE;
smallCanvas.height = GRID_SIZE;
const smallCtx = smallCanvas.getContext("2d", { willReadFrequently: true });

let classes = [...DEFAULT_CLASSES];
let selectedClass = classes[0];
let dataset = [];
let isDrawing = false;
let hasInk = false;
let lastResult = null;


function normalize(vec) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq) || 1;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm;
  }
  return out;
}

function dotProduct(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

function blurGrid(src) {
  const out = new Float32Array(GRID_SIZE * GRID_SIZE);
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      let sum = 0;
      let weight = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= GRID_SIZE || ny >= GRID_SIZE) continue;
          const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
          sum += src[ny * GRID_SIZE + nx] * w;
          weight += w;
        }
      }
      out[y * GRID_SIZE + x] = sum / weight;
    }
  }
  return out;
}

function drawGrid(canvas, grid, normalizeMax = false) {
  const targetCtx = canvas.getContext("2d");
  const cell = canvas.width / GRID_SIZE;
  targetCtx.clearRect(0, 0, canvas.width, canvas.height);
  if (!grid) return;

  const maxVal = normalizeMax ? Math.max(...grid) : 1;
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const intensity = maxVal ? grid[y * GRID_SIZE + x] / maxVal : 0;
      if (intensity > 0.05) {
        targetCtx.fillStyle = `rgba(13, 59, 142, ${intensity.toFixed(2)})`;
        targetCtx.fillRect(x * cell, y * cell, cell, cell);
      }
    }
  }
}

function extractFeatures() {
  const width = drawCanvas.width;
  const height = drawCanvas.height;
  const pixels = ctx.getImageData(0, 0, width, height).data;

  let minX = width;
  let minY = height;
  let maxX = 0;
  let maxY = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (pixels[(y * width + x) * 4 + 3] > 20) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) return null;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  const pad = 2;
  const inner = GRID_SIZE - pad * 2;

  smallCtx.clearRect(0, 0, GRID_SIZE, GRID_SIZE);
  smallCtx.drawImage(drawCanvas, minX, minY, boxW, boxH, pad, pad, inner, inner);

  const smallPixels = smallCtx.getImageData(0, 0, GRID_SIZE, GRID_SIZE).data;
  const raw = new Float32Array(GRID_SIZE * GRID_SIZE);
  for (let i = 0; i < raw.length; i++) {
    raw[i] = smallPixels[i * 4 + 3] / 255;
  }

  drawGrid(previewCanvas, raw, true);

  const hog = new Float32Array(8);
  for (let y = 1; y < GRID_SIZE - 1; y++) {
    for (let x = 1; x < GRID_SIZE - 1; x++) {
      const gx =
        -raw[(y - 1) * GRID_SIZE + x - 1] + raw[(y - 1) * GRID_SIZE + x + 1] -
        2 * raw[y * GRID_SIZE + x - 1] + 2 * raw[y * GRID_SIZE + x + 1] -
        raw[(y + 1) * GRID_SIZE + x - 1] + raw[(y + 1) * GRID_SIZE + x + 1];
      const gy =
        -raw[(y - 1) * GRID_SIZE + x - 1] - 2 * raw[(y - 1) * GRID_SIZE + x] - raw[(y - 1) * GRID_SIZE + x + 1] +
        raw[(y + 1) * GRID_SIZE + x - 1] + 2 * raw[(y + 1) * GRID_SIZE + x] + raw[(y + 1) * GRID_SIZE + x + 1];

      const mag = Math.hypot(gx, gy);
      if (mag >= 0.05) {
        let angle = Math.atan2(gy, gx);
        if (angle < 0) angle += Math.PI;
        const bin = Math.min(7, Math.floor((angle / Math.PI) * 8));
        hog[bin] += mag;
      }
    }
  }

  return {
    raw,
    vector: normalize(blurGrid(blurGrid(raw))),
    hog: normalize(hog),
    aspect: Math.min(3, Math.max(0.33, boxW / boxH))
  };
}

function similarity(a, b) {
  const aspectMatch = Math.min(a.aspect, b.aspect) / Math.max(a.aspect, b.aspect);
  return (
    dotProduct(a.vector, b.vector) * 0.56 +
    dotProduct(a.hog, b.hog) * 0.34 +
    aspectMatch * 0.10
  );
}

function classify(features) {
  const trainedClasses = new Set(dataset.map((d) => d.label)).size;
  if (!features || trainedClasses < 2) return null;

  const scores = {};
  let maxScore = -Infinity;

  for (const label of classes) {
    const samples = dataset.filter((d) => d.label === label);
    if (!samples.length) continue;

    const avgVec = new Float32Array(GRID_SIZE * GRID_SIZE);
    const avgHog = new Float32Array(8);
    let avgAspect = 0;
    let bestSim = 0;

    for (const sample of samples) {
      for (let i = 0; i < avgVec.length; i++) avgVec[i] += sample.vector[i];
      for (let i = 0; i < 8; i++) avgHog[i] += sample.hog[i];
      avgAspect += sample.aspect;
      bestSim = Math.max(bestSim, similarity(features, sample));
    }

    const centroid = {
      vector: normalize(avgVec),
      hog: normalize(avgHog),
      aspect: avgAspect / samples.length
    };

    const combined = similarity(features, centroid) * 0.45 + bestSim * 0.55;
    scores[label] = combined;
    if (combined > maxScore) maxScore = combined;
  }

  let sumExp = 0;
  const expScores = {};
  for (const label of classes) {
    const exp = scores[label] == null ? 0 : Math.exp((scores[label] - maxScore) * 32);
    expScores[label] = exp;
    sumExp += exp;
  }

  const probs = classes
    .map((label) => ({ label, pct: sumExp > 0 ? Math.round((expScores[label] / sumExp) * 100) : 0 }))
    .sort((a, b) => b.pct - a.pct);

  return { best: probs[0], probs };
}


function getCanvasPoint(e) {
  const rect = drawCanvas.getBoundingClientRect();
  const pointer = e.touches ? e.touches[0] : e;
  return {
    x: ((pointer.clientX - rect.left) / rect.width) * drawCanvas.width,
    y: ((pointer.clientY - rect.top) / rect.height) * drawCanvas.height
  };
}

function startDraw(e) {
  if (!selectedClass && dataset.length === 0) return;
  e.preventDefault();
  isDrawing = true;
  hasInk = true;
  const pt = getCanvasPoint(e);
  ctx.beginPath();
  ctx.moveTo(pt.x, pt.y);
}

function moveDraw(e) {
  if (!isDrawing) return;
  e.preventDefault();
  const pt = getCanvasPoint(e);
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 16;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineTo(pt.x, pt.y);
  ctx.stroke();
}

function endDraw() {
  if (!isDrawing) return;
  isDrawing = false;
  runLivePrediction();
}

function setGuessBar(text, pct, isHit) {
  const topLabel = byId("topLabel");
  topLabel.textContent = text;
  topLabel.className = isHit ? "guess-bar-text hit" : "guess-bar-text placeholder";
  byId("guessBarFill").style.width = `${pct}%`;
  byId("topConf").textContent = isHit ? `${pct}%` : "";
}

function clearCanvas() {
  ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  hasInk = false;
  setGuessBar("Draw to classify", 0, false);
  renderBars(null);
}

function countSamples(label) {
  return dataset.filter((d) => d.label === label).length;
}

function runLivePrediction() {
  if (!hasInk) return;
  const result = classify(extractFeatures());
  if (!result) {
    setGuessBar("Draw to classify", 0, false);
    return;
  }
  setGuessBar(result.best.label, result.best.pct, true);
  renderBars(result);
}

function teachCurrentSketch() {
  if (!hasInk || !selectedClass) return;
  const features = extractFeatures();
  if (!features) return;

  dataset.push({ label: selectedClass, ...features });
  saveState();
  updateHeader(true);
  clearCanvas();
}


function renderGallery(scrollToEnd = false) {
  galleryGrid.innerHTML = "";
  const items = dataset
    .map((sample, index) => ({ sample, index }))
    .filter((entry) => entry.sample.label === selectedClass);

  byId("samplesTitle").textContent = selectedClass ? `SAMPLES · ${items.length}` : "SAMPLES";

  const frag = document.createDocumentFragment();
  for (const { sample, index } of items) {
    const box = createEl("div", "sample-thumb");
    box.title = "Click to delete sample";

    const thumb = createEl("canvas");
    thumb.width = 48;
    thumb.height = 48;
    drawGrid(thumb, sample.raw);

    box.appendChild(thumb);
    box.onclick = () => {
      dataset.splice(index, 1);
      saveState();
      renderBars(lastResult);
      renderGallery(false);
      if (hasInk) runLivePrediction();
    };
    frag.appendChild(box);
  }
  galleryGrid.appendChild(frag);
  if (scrollToEnd) galleryGrid.scrollTo({ top: galleryGrid.scrollHeight, behavior: "smooth" });
}

function renderBars(result) {
  lastResult = result;
  const pctMap = Object.fromEntries((result?.probs || []).map((p) => [p.label, p.pct]));
  const prevScroll = barsContainer.scrollTop;
  const frag = document.createDocumentFragment();

  for (const label of classes) {
    const pct = pctMap[label] || 0;
    const count = countSamples(label);
    const isSelected = label === selectedClass;

    const wrap = createEl("div", isSelected ? "class-item is-selected" : "class-item");

    const delBtn = createEl("button", "del-class");
    delBtn.type = "button";
    delBtn.title = "Delete class";
    delBtn.innerHTML = TRASH_ICON;
    delBtn.onclick = () => deleteClass(label);

    const badge = count > 0 ? `<span class="bar-badge">${count}</span>` : "";
    const pctPill = count > 0 && pct > 0 ? `<span class="bar-pct">${pct}%</span>` : "";

    const row = createEl("div", "bar-row");
    row.classList.toggle("selected", isSelected);
    row.classList.toggle("filled", pct >= 30);
    row.innerHTML = `<div class="bar-fill" style="width:${pct}%"></div><div class="bar-meta"><span class="bar-name"></span><span class="bar-pills">${badge}${pctPill}</span></div>`;
    row.querySelector(".bar-name").textContent = label;
    row.onclick = () => {
      selectedClass = selectedClass === label ? null : label;
      updateHeader();
      renderBars(lastResult);
    };

    wrap.append(delBtn, row);
    frag.appendChild(wrap);
  }

  barsContainer.innerHTML = "";
  barsContainer.appendChild(frag);
  barsContainer.scrollTop = prevScroll;
}

function updateHeader(scrollGalleryToEnd = false) {
  drawCanvas.classList.toggle("locked", !(selectedClass || dataset.length > 0));
  teachBtn.disabled = !selectedClass;
  renderGallery(scrollGalleryToEnd);
}

function addNewClass() {
  const name = newClassInput.value.trim();
  if (!name || classes.includes(name)) return;
  classes.push(name);
  selectedClass = name;
  newClassInput.value = "";
  saveState();
  updateHeader();
  renderBars(lastResult);
  barsContainer.scrollTo({ top: barsContainer.scrollHeight, behavior: "smooth" });
}

function deleteClass(label) {
  classes = classes.filter((c) => c !== label);
  dataset = dataset.filter((d) => d.label !== label);
  if (selectedClass === label) selectedClass = classes[0] || null;
  saveState();
  updateHeader();
  renderBars(null);
}

function resetAll() {
  classes = [...DEFAULT_CLASSES];
  selectedClass = classes[0];
  dataset = [];
  localStorage.removeItem(STORAGE_KEY);
  updateHeader();
  clearCanvas();
}

function saveState() {
  try {
    const savedDataset = dataset.map((s) => {
      const item = { label: s.label, aspect: s.aspect };
      for (const key of VECTOR_KEYS) item[key] = [...s[key]];
      return item;
    });
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ classes, dataset: savedDataset }));
  } catch {}
}

function loadState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (!saved || !Array.isArray(saved.classes)) return;
    classes = saved.classes;
    selectedClass = classes[0] || null;
    dataset = (saved.dataset || []).map((s) => {
      const item = { label: s.label, aspect: s.aspect };
      for (const key of VECTOR_KEYS) item[key] = new Float32Array(s[key]);
      return item;
    });
  } catch {}
}

function syncAddButton() {
  const hasText = newClassInput.value.trim().length > 0;
  addClassBtn.textContent = hasText ? "✓" : "+";
  addClassBtn.classList.toggle("ready", hasText);
}


drawCanvas.addEventListener("mousedown", startDraw);
drawCanvas.addEventListener("mousemove", moveDraw);
window.addEventListener("mouseup", endDraw);
drawCanvas.addEventListener("touchstart", startDraw, { passive: false });
drawCanvas.addEventListener("touchmove", moveDraw, { passive: false });
window.addEventListener("touchend", endDraw);

teachBtn.onclick = teachCurrentSketch;
byId("clearBtn").onclick = clearCanvas;
byId("resetAllBtn").onclick = resetAll;

newClassInput.addEventListener("input", syncAddButton);
newClassInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    addNewClass();
    syncAddButton();
  }
});
addClassBtn.addEventListener("click", () => {
  if (!newClassInput.value.trim()) {
    newClassInput.focus();
    return;
  }
  addNewClass();
  syncAddButton();
});

loadState();
updateHeader();
renderBars(null);
