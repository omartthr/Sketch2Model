import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// =========================================================================
// STATE
// =========================================================================
const state = {
  sessionId: null,
  data: null,
  bgImage: null,
  tool: "select",         // select | wall | door | window | delete
  strategy: "topofeedback_v2",
  opacity: 0.65,
  wallHeight: 2.8,
  wireframe: false,
  hoveredCandId: null,
  drawStart: null,
  drawCurr: null,
  sessionStartMs: null,
  timerInterval: null,
};

// DOM refs
const canvas2d = document.getElementById("canvas2d");
const ctx2d = canvas2d.getContext("2d");
const emptyOverlay = document.getElementById("emptyOverlay");
const dropZone = document.getElementById("dropZone");
const sampleSelect = document.getElementById("sampleSelect");
const fileInput = document.getElementById("fileInput");
const sensitivitySlider = document.getElementById("sensitivitySlider");
const sensitivityVal = document.getElementById("sensitivityVal");
const opacitySlider = document.getElementById("opacitySlider");
const heightSlider = document.getElementById("heightSlider");
const heightVal = document.getElementById("heightVal");
const exportObjBtn = document.getElementById("exportObjBtn");
const exportJsonBtn = document.getElementById("exportJsonBtn");
const candidateList = document.getElementById("candidateList");
const toastEl = document.getElementById("toast");

// =========================================================================
// THREE.JS REAL-TIME 3D ARCHITECTURAL VIEWER
// =========================================================================
const viewport3d = document.getElementById("viewport3d");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f172a);

const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
camera.position.set(11, 13, 13);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
viewport3d.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI / 2 - 0.03;

// Studio architectural lighting
scene.add(new THREE.AmbientLight(0xdbeafe, 0.65));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.15);
dirLight.position.set(12, 22, 10);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(1024, 1024);
dirLight.shadow.camera.near = 1;
dirLight.shadow.camera.far = 60;
const d = 14;
dirLight.shadow.camera.left = -d;
dirLight.shadow.camera.right = d;
dirLight.shadow.camera.top = d;
dirLight.shadow.camera.bottom = -d;
scene.add(dirLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.35);
fillLight.position.set(-10, 8, -10);
scene.add(fillLight);

// Architectural ground grid
const gridHelper = new THREE.GridHelper(24, 24, 0x334155, 0x1e293b);
gridHelper.position.y = -0.13;
scene.add(gridHelper);

const buildingGroup = new THREE.Group();
scene.add(buildingGroup);

function resize3D() {
  const w = Math.max(10, viewport3d.clientWidth);
  const h = Math.max(10, viewport3d.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
new ResizeObserver(resize3D).observe(viewport3d);
resize3D();

function animate3D() {
  requestAnimationFrame(animate3D);
  controls.update();
  renderer.render(scene, camera);
}
animate3D();

function setCameraPreset(preset) {
  controls.target.set(0, 1.0, 0);
  if (preset === "iso") camera.position.set(11.5, 13.0, 12.5);
  else if (preset === "top") camera.position.set(0, 21.0, 0.01);
  else if (preset === "front") camera.position.set(0, 5.5, 17.5);
  controls.update();
}

function rebuild3DFromPlanGraph(plan) {
  // Dispose previous meshes cleanly
  while (buildingGroup.children.length > 0) {
    const child = buildingGroup.children.pop();
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  }
  if (!plan || !plan.nodes || plan.nodes.length === 0) return;

  const ppm = 40.0;
  const cx = (plan.width || 512) * 0.5;
  const cy = (plan.height || 512) * 0.5;
  const toM = (px, py) => [(px - cx) / ppm, (py - cy) / ppm];

  const nmap = Object.fromEntries(plan.nodes.map((n) => [n.id, n]));
  const wallH = state.wallHeight;

  // Floor slab bounding box
  const xs = plan.nodes.map((n) => n.x);
  const ys = plan.nodes.map((n) => n.y);
  const minX = Math.min(...xs) - 16;
  const maxX = Math.max(...xs) + 16;
  const minY = Math.min(...ys) - 16;
  const maxY = Math.max(...ys) + 16;
  const slabW = Math.max(1.0, (maxX - minX) / ppm);
  const slabD = Math.max(1.0, (maxY - minY) / ppm);
  const [sx, sz] = toM(0.5 * (minX + maxX), 0.5 * (minY + maxY));

  const slabGeo = new THREE.BoxGeometry(slabW, 0.12, slabD);
  const slabMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    roughness: 0.9,
    wireframe: state.wireframe,
  });
  const slabMesh = new THREE.Mesh(slabGeo, slabMat);
  slabMesh.position.set(sx, -0.06, sz);
  slabMesh.receiveShadow = true;
  buildingGroup.add(slabMesh);

  // Enclosed rooms colored floor pads
  const roomPalette = [0x334155, 0x1e3a5f, 0x1e3f3b, 0x3b3355, 0x3f3328];
  (plan.rooms || []).forEach((room, rIdx) => {
    if (!room.polygon || room.polygon.length < 3) return;
    const shape = new THREE.Shape();
    room.polygon.forEach(([px, py], i) => {
      const [mx, mz] = toM(px, py);
      if (i === 0) shape.moveTo(mx, -mz);
      else shape.lineTo(mx, -mz);
    });
    const rGeo = new THREE.ShapeGeometry(shape);
    const rMat = new THREE.MeshStandardMaterial({
      color: roomPalette[rIdx % roomPalette.length],
      roughness: 0.85,
      side: THREE.DoubleSide,
      wireframe: state.wireframe,
    });
    const rMesh = new THREE.Mesh(rGeo, rMat);
    rMesh.rotation.x = -Math.PI / 2;
    rMesh.position.y = 0.015;
    rMesh.receiveShadow = true;
    buildingGroup.add(rMesh);
  });

  // Extruded architectural walls
  const matWall = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    roughness: 0.65,
    metalness: 0.05,
    wireframe: state.wireframe,
  });
  const matWallVerified = new THREE.MeshStandardMaterial({
    color: 0x99f6e4,
    roughness: 0.55,
    metalness: 0.08,
    wireframe: state.wireframe,
  });

  (plan.walls || []).forEach((w) => {
    const a = nmap[w.source];
    const b = nmap[w.target];
    if (!a || !b) return;
    const [x1, z1] = toM(a.x, a.y);
    const [x2, z2] = toM(b.x, b.y);
    const len = Math.hypot(x2 - x1, z2 - z1);
    if (len < 0.05) return;
    const thick = Math.max(0.14, Math.min(0.32, (w.thickness || 6.0) / ppm));
    const geo = new THREE.BoxGeometry(len + thick * 0.65, wallH, thick);
    const mesh = new THREE.Mesh(geo, w.verified ? matWallVerified : matWall);
    mesh.position.set(0.5 * (x1 + x2), wallH * 0.5, 0.5 * (z1 + z2));
    mesh.rotation.y = -Math.atan2(z2 - z1, x2 - x1);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    buildingGroup.add(mesh);
  });

  // Doors (warm architectural wood/amber) and Windows (translucent sky glass)
  const matDoor = new THREE.MeshStandardMaterial({
    color: 0xd97706,
    roughness: 0.5,
    wireframe: state.wireframe,
  });
  const matWindow = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    roughness: 0.2,
    metalness: 0.15,
    transparent: true,
    opacity: 0.78,
    wireframe: state.wireframe,
  });

  (plan.openings || []).forEach((op) => {
    const [ox, oz] = toM(op.x, op.y);
    const ow = Math.max(0.55, (op.width || 30) / ppm);
    const isDoor = op.kind === "door";
    const h = isDoor ? Math.min(2.15, wallH - 0.15) : Math.min(1.25, wallH * 0.48);
    const yMid = isDoor ? h * 0.5 : Math.min(wallH * 0.55, 0.9 + h * 0.5);
    const geo = new THREE.BoxGeometry(ow, h, 0.28);
    const mesh = new THREE.Mesh(geo, isDoor ? matDoor : matWindow);
    mesh.position.set(ox, yMid, oz);
    mesh.rotation.y = -((op.angle_deg || 0) * Math.PI) / 180.0;
    mesh.castShadow = true;
    buildingGroup.add(mesh);
  });
}

// =========================================================================
// 2D INTERACTIVE CANVAS RENDERER
// =========================================================================
function render2D() {
  ctx2d.clearRect(0, 0, 512, 512);
  ctx2d.fillStyle = "#ffffff";
  ctx2d.fillRect(0, 0, 512, 512);

  if (state.bgImage) {
    ctx2d.save();
    ctx2d.globalAlpha = state.opacity;
    ctx2d.drawImage(state.bgImage, 0, 0, 512, 512);
    ctx2d.restore();
  }

  const d = state.data;
  if (!d || !d.plan_graph) return;
  const plan = d.plan_graph;
  const nmap = Object.fromEntries((plan.nodes || []).map((n) => [n.id, n]));

  // 1. Enclosed room fills
  const roomColors = [
    "rgba(56, 189, 248, 0.14)",
    "rgba(16, 185, 129, 0.14)",
    "rgba(245, 158, 11, 0.14)",
    "rgba(139, 92, 246, 0.14)",
  ];
  (plan.rooms || []).forEach((room, idx) => {
    if (!room.polygon || room.polygon.length < 3) return;
    ctx2d.beginPath();
    room.polygon.forEach(([x, y], i) => (i === 0 ? ctx2d.moveTo(x, y) : ctx2d.lineTo(x, y)));
    ctx2d.closePath();
    ctx2d.fillStyle = roomColors[idx % roomColors.length];
    ctx2d.fill();
  });

  // 2. Structural walls
  (plan.walls || []).forEach((w) => {
    const a = nmap[w.source];
    const b = nmap[w.target];
    if (!a || !b) return;
    ctx2d.beginPath();
    ctx2d.moveTo(a.x, a.y);
    ctx2d.lineTo(b.x, b.y);
    ctx2d.lineCap = "round";
    ctx2d.lineWidth = Math.max(4, Math.min(9, w.thickness || 5.5));
    ctx2d.strokeStyle = w.verified ? "#0f766e" : "#1e293b";
    ctx2d.stroke();
  });

  // 3. Ranked Active Candidates (TopoFeedback v2 / BADGE amber dashed bridges)
  (d.candidates || []).forEach((c) => {
    const isHi = c.id === state.hoveredCandId;
    ctx2d.save();
    ctx2d.beginPath();
    ctx2d.setLineDash([6, 4]);
    ctx2d.moveTo(c.x1, c.y1);
    ctx2d.lineTo(c.x2, c.y2);
    ctx2d.lineWidth = isHi ? 5 : 3.2;
    ctx2d.strokeStyle = isHi ? "#1d4ed8" : "#f59e0b";
    ctx2d.stroke();
    ctx2d.setLineDash([]);

    // Numbered pill at midpoint
    const mx = 0.5 * (c.x1 + c.x2);
    const my = 0.5 * (c.y1 + c.y2);
    ctx2d.beginPath();
    ctx2d.arc(mx, my, isHi ? 10 : 8.5, 0, Math.PI * 2);
    ctx2d.fillStyle = isHi ? "#1d4ed8" : "#f59e0b";
    ctx2d.fill();
    ctx2d.fillStyle = "#ffffff";
    ctx2d.font = "bold 10px monospace";
    ctx2d.textAlign = "center";
    ctx2d.textBaseline = "middle";
    ctx2d.fillText(String(c.rank), mx, my);
    ctx2d.restore();
  });

  // 4. Openings (doors & windows)
  (plan.openings || []).forEach((op) => {
    const rad = ((op.angle_deg || 0) * Math.PI) / 180;
    const hw = Math.max(10, (op.width || 28) * 0.5);
    const x1 = op.x - Math.cos(rad) * hw;
    const y1 = op.y - Math.sin(rad) * hw;
    const x2 = op.x + Math.cos(rad) * hw;
    const y2 = op.y + Math.sin(rad) * hw;
    ctx2d.beginPath();
    ctx2d.moveTo(x1, y1);
    ctx2d.lineTo(x2, y2);
    ctx2d.lineWidth = 6;
    ctx2d.lineCap = "butt";
    ctx2d.strokeStyle = op.kind === "door" ? "#ea580c" : "#0284c7";
    ctx2d.stroke();
  });

  // 5. Dangling endpoint markers (red rings)
  const danglingSet = new Set((d.topology && d.topology.dangling_node_ids) || []);
  (plan.nodes || []).forEach((n) => {
    if (danglingSet.has(n.id)) {
      ctx2d.beginPath();
      ctx2d.arc(n.x, n.y, 7.5, 0, Math.PI * 2);
      ctx2d.lineWidth = 2;
      ctx2d.strokeStyle = "#dc2626";
      ctx2d.stroke();
    } else {
      ctx2d.beginPath();
      ctx2d.arc(n.x, n.y, 2.8, 0, Math.PI * 2);
      ctx2d.fillStyle = "#475569";
      ctx2d.fill();
    }
  });

  // 6. Live wall drawing preview
  if (state.tool === "wall" && state.drawStart && state.drawCurr) {
    ctx2d.save();
    ctx2d.beginPath();
    ctx2d.setLineDash([5, 4]);
    ctx2d.moveTo(state.drawStart.x, state.drawStart.y);
    ctx2d.lineTo(state.drawCurr.x, state.drawCurr.y);
    ctx2d.lineWidth = 4;
    ctx2d.strokeStyle = "#1d4ed8";
    ctx2d.stroke();
    ctx2d.restore();
  }
}

// =========================================================================
// UI & TELEMETRY UPDATES
// =========================================================================
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => {
    toastEl.hidden = true;
  }, 2600);
}

function getElapsedSec() {
  if (!state.sessionStartMs) return 0.0;
  return Number(((Date.now() - state.sessionStartMs) / 1000).toFixed(1));
}

function startTimer() {
  state.sessionStartMs = Date.now();
  clearInterval(state.timerInterval);
  const badge = document.getElementById("timerBadge");
  state.timerInterval = setInterval(() => {
    badge.textContent = `${getElapsedSec().toFixed(1)}s`;
  }, 200);
}

function applySessionPayload(payload, resetTimer = false) {
  state.sessionId = payload.session_id;
  state.data = payload;
  emptyOverlay.style.display = "none";
  exportObjBtn.disabled = false;
  exportJsonBtn.disabled = false;
  if (resetTimer) startTimer();

  document.getElementById("planTitleBadge").textContent = payload.title || "Plan";
  document.getElementById("meshBadge").textContent = `${payload.mesh_stats.num_faces} yüzey · ${payload.mesh_stats.num_walls} duvar`;

  const tvr = payload.topology.topological_validity_rate;
  const gain = payload.tvr_gain;
  document.getElementById("metricTvr").textContent = `${(tvr * 100).toFixed(1)}%`;
  document.getElementById("metricTvrGain").textContent =
    `Başlangıç: ${(payload.initial_tvr * 100).toFixed(1)}% (${gain >= 0 ? "+" : ""}${(gain * 100).toFixed(1)}p)`;
  document.getElementById("metricRooms").textContent = String((payload.plan_graph.rooms || []).length);
  document.getElementById("metricWalls").textContent = `${(payload.plan_graph.walls || []).length} duvar`;
  document.getElementById("metricDangling").textContent = String((payload.topology.dangling_node_ids || []).length);
  document.getElementById("metricOpenings").textContent = `${(payload.plan_graph.openings || []).length} kapı/pencere`;

  const mem = payload.cl_memory || {};
  document.getElementById("metricMemory").textContent = `${mem.total_corrections || 0}/${mem.max_capacity || 240}`;
  document.getElementById("metricDrift").textContent = `Drift L2: ${(mem.weight_drift_l2 || 0).toFixed(3)}`;

  // Load background image if updated
  if (payload.background_data_url) {
    const img = new Image();
    img.onload = () => {
      state.bgImage = img;
      render2D();
    };
    img.src = payload.background_data_url;
  } else {
    render2D();
  }

  renderCandidateList(payload.candidates || []);
  rebuild3DFromPlanGraph(payload.plan_graph);
}

function renderCandidateList(candidates) {
  document.getElementById("candCountBadge").textContent = `${candidates.length} aday`;
  if (!candidates.length) {
    candidateList.innerHTML = `<div class="empty-list">Açık duvar boşluğu kalmadı! 2B/3B plan topolojik olarak temiz veya manuel araçlarla düzenleyebilirsin.</div>`;
    return;
  }
  candidateList.innerHTML = "";
  candidates.forEach((c) => {
    const el = document.createElement("div");
    el.className = "cand-item";
    el.innerHTML = `
      <div class="cand-top">
        <span>#${c.rank} Köprü (${c.length_px} px)</span>
        <span>Skor: ${c.score}</span>
      </div>
      <div class="cand-metrics">p=${c.prob} · U=${c.uncertainty} · T=${c.topo_impact}</div>
      <div class="cand-btns">
        <button class="btn-accept">✓ Kabul Et</button>
        <button class="btn-reject">✗ Reddet</button>
      </div>
    `;
    el.addEventListener("mouseenter", () => {
      state.hoveredCandId = c.id;
      render2D();
    });
    el.addEventListener("mouseleave", () => {
      state.hoveredCandId = null;
      render2D();
    });
    el.querySelector(".btn-accept").addEventListener("click", () =>
      sendFeedback({ action: "accept_candidate", candidate_id: c.id })
    );
    el.querySelector(".btn-reject").addEventListener("click", () =>
      sendFeedback({ action: "reject_candidate", candidate_id: c.id })
    );
    candidateList.appendChild(el);
  });
}

// =========================================================================
// API CALLS
// =========================================================================
async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  sampleSelect.innerHTML = "";
  (data.samples || []).forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `[${s.badge}] ${s.name}`;
    sampleSelect.appendChild(opt);
  });
}

async function analyzeSample(sampleId) {
  showToast("Plan analiz ediliyor ve 3B model oluşturuluyor...");
  const res = await fetch("/api/analyze/sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sample_id: sampleId, strategy: state.strategy }),
  });
  if (!res.ok) {
    showToast("Örnek yüklenemedi.");
    return;
  }
  const payload = await res.json();
  applySessionPayload(payload, true);
  showToast(`Hazır! ${payload.candidates.length} öncelikli TopoFeedback önerisi bulundu.`);
}

async function uploadFile(file) {
  if (!file) return;
  showToast(`"${file.name}" işleniyor (Deskew + Vektörleştirme + 3B)...`);
  const fd = new FormData();
  fd.append("file", file);
  fd.append("strategy", state.strategy);
  fd.append("sensitivity", sensitivitySlider.value);
  fd.append("auto_deskew", "true");
  const res = await fetch("/api/analyze/upload", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    showToast(err.detail || "Dosya analiz edilemedi.");
    return;
  }
  const payload = await res.json();
  applySessionPayload(payload, true);
  showToast(`"${file.name}" 2B/3B modele dönüştürüldü!`);
}

async function sendFeedback(body) {
  if (!state.sessionId) return;
  const res = await fetch(`/api/session/${state.sessionId}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...body,
      elapsed_sec: getElapsedSec(),
      wall_height_m: state.wallHeight,
    }),
  });
  if (!res.ok) return;
  const payload = await res.json();
  applySessionPayload(payload, false);
  if (body.action === "accept_candidate") {
    showToast("Köprü onaylandı → 3B model & DER++ sürekli bellek güncellendi!");
  } else if (body.action === "reject_candidate") {
    showToast("Köprü reddedildi → DER++ belleğine negatif örnek işlendi.");
  }
}

// =========================================================================
// CANVAS INTERACTION (CLICK / DRAG FOR 2D EDITING)
// =========================================================================
function canvasPoint(evt) {
  const rect = canvas2d.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) / rect.width) * 512,
    y: ((evt.clientY - rect.top) / rect.height) * 512,
  };
}

function pointToSegDist(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

canvas2d.addEventListener("mousedown", (e) => {
  if (!state.data) return;
  const pt = canvasPoint(e);

  if (state.tool === "wall") {
    state.drawStart = pt;
    state.drawCurr = pt;
    render2D();
    return;
  }

  if (state.tool === "select") {
    // Check if user clicked on an amber candidate bridge -> instant Accept!
    for (const c of state.data.candidates || []) {
      if (pointToSegDist(pt.x, pt.y, c.x1, c.y1, c.x2, c.y2) <= 11) {
        sendFeedback({ action: "accept_candidate", candidate_id: c.id });
        return;
      }
    }
  } else if (state.tool === "door" || state.tool === "window") {
    sendFeedback({ action: "add_opening", x1: pt.x, y1: pt.y, opening_kind: state.tool });
  } else if (state.tool === "delete") {
    // Check openings first, then walls
    for (const op of state.data.plan_graph.openings || []) {
      if (Math.hypot(pt.x - op.x, pt.y - op.y) <= 16) {
        sendFeedback({ action: "delete_opening", opening_id: op.id });
        return;
      }
    }
    const nmap = Object.fromEntries(state.data.plan_graph.nodes.map((n) => [n.id, n]));
    for (const w of state.data.plan_graph.walls || []) {
      const a = nmap[w.source];
      const b = nmap[w.target];
      if (a && b && pointToSegDist(pt.x, pt.y, a.x, a.y, b.x, b.y) <= 9) {
        sendFeedback({ action: "delete_wall", wall_id: w.id });
        return;
      }
    }
  }
});

canvas2d.addEventListener("mousemove", (e) => {
  if (!state.data) return;
  const pt = canvasPoint(e);
  if (state.tool === "wall" && state.drawStart) {
    state.drawCurr = pt;
    render2D();
    return;
  }
  if (state.tool === "select") {
    let found = null;
    for (const c of state.data.candidates || []) {
      if (pointToSegDist(pt.x, pt.y, c.x1, c.y1, c.x2, c.y2) <= 11) {
        found = c.id;
        break;
      }
    }
    if (found !== state.hoveredCandId) {
      state.hoveredCandId = found;
      render2D();
    }
  }
});

window.addEventListener("mouseup", () => {
  if (state.tool === "wall" && state.drawStart && state.drawCurr) {
    const a = state.drawStart;
    const b = state.drawCurr;
    state.drawStart = null;
    state.drawCurr = null;
    if (Math.hypot(b.x - a.x, b.y - a.y) >= 10) {
      sendFeedback({ action: "add_wall", x1: a.x, y1: a.y, x2: b.x, y2: b.y });
    } else {
      render2D();
    }
  }
});

// =========================================================================
// WIRE UP CONTROLS
// =========================================================================
document.getElementById("loadSampleBtn").addEventListener("click", () => {
  if (sampleSelect.value) analyzeSample(sampleSelect.value);
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) uploadFile(e.target.files[0]);
  e.target.value = "";
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
});

sensitivitySlider.addEventListener("input", () => {
  sensitivityVal.textContent = Number(sensitivitySlider.value).toFixed(1);
});

opacitySlider.addEventListener("input", () => {
  state.opacity = Number(opacitySlider.value);
  render2D();
});

heightSlider.addEventListener("input", () => {
  state.wallHeight = Number(heightSlider.value);
  heightVal.textContent = `${state.wallHeight.toFixed(1)}m`;
  if (state.data) rebuild3DFromPlanGraph(state.data.plan_graph);
});

document.querySelectorAll(".tool-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.tool = btn.dataset.tool;
  });
});

document.querySelectorAll(".cam-btn[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => setCameraPreset(btn.dataset.cam));
});

document.getElementById("wireframeBtn").addEventListener("click", (e) => {
  state.wireframe = !state.wireframe;
  e.currentTarget.classList.toggle("active", state.wireframe);
  if (state.data) rebuild3DFromPlanGraph(state.data.plan_graph);
});

document.querySelectorAll(".strat-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".strat-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.strategy = btn.dataset.strategy;
    document.getElementById("strategyHint").textContent =
      state.strategy === "topofeedback_v2"
        ? "Topoloji ihlal etkisi T(i) + temsiliyet R(i) ağırlıklı gradyan çeşitliliği ile kritik duvar boşluklarını öne alır."
        : "Yalnızca gradyan büyüklüğü ve k-means++ çeşitliliği ile (topoloji ağırlığı olmadan) aday kenar seçer.";

    if (state.sessionId) {
      const res = await fetch(`/api/session/${state.sessionId}/strategy`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ strategy: state.strategy }),
      });
      if (res.ok) applySessionPayload(await res.json(), false);
    }
  });
});

document.getElementById("resetMemoryBtn").addEventListener("click", async () => {
  const res = await fetch("/api/memory/reset", { method: "POST" });
  if (res.ok) {
    showToast("Sürekli öğrenme (DER++) belleği sıfırlandı.");
    if (state.sessionId) {
      const r2 = await fetch(`/api/session/${state.sessionId}/strategy`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ strategy: state.strategy }),
      });
      if (r2.ok) applySessionPayload(await r2.json(), false);
    }
  }
});

exportObjBtn.addEventListener("click", () => {
  if (state.sessionId) window.open(`/api/session/${state.sessionId}/export/obj`, "_blank");
});

exportJsonBtn.addEventListener("click", () => {
  if (state.sessionId) window.open(`/api/session/${state.sessionId}/export/json`, "_blank");
});

// Boot: load sample list and auto-open the first hand-drawn apartment sketch!
loadSamples().then(() => {
  if (sampleSelect.options.length > 0) {
    analyzeSample(sampleSelect.options[0].value);
  }
});
