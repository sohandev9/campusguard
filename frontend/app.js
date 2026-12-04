const $ = (id) => document.getElementById(id);

/* ===== State ===== */
let videoId = null;
let videoMeta = null;          // {frames, fps, duration_s, resolution} from /upload
let ws = null;
let alertCount = 0;
let sessionStart = null;
let statusTimer = null;
let lastPoll = null;           // {t, frames} for FPS
let soundOn = false;
let audioCtx = null;
const counts = { fall: 0, fight: 0, bags: 0 };

/* ===== DOM references ===== */
const videoFeed      = $("videoFeed");
const placeholder    = $("videoPlaceholder");
const videoInput     = $("videoInput");
const filename       = $("filename");
const startBtn       = $("startBtn");
const stopBtn        = $("stopBtn");
const alertList      = $("alertList");
const eventCount     = $("eventCount");
const toast          = $("toast");
const stage          = $("videoStage");

/* ===== Alert type mapping ===== */
const moduleMap = { fall: "fall", fight: "fight", bag: "bags", error: "error" };
const titleMap = {
  fall: "FALL DETECTED", fight: "FIGHT DETECTED", bags: "UNATTENDED BAG",
  error: "SYSTEM ERROR", tracker: "ALERT",
};
const kpiEl = { fall: $("kpiFall"), fight: $("kpiFight"), bags: $("kpiBags") };
const iconSvg = {
  fall: '<svg viewBox="0 0 24 24"><circle cx="15" cy="4" r="2"/><path d="M13 7 8 9l-2 5h2l1.4-3.3L11 12l-3 7h2.2l2.3-5.2L15 16v5h2v-6.2l-2.6-2.4.9-2.6 2 1.6H21v-2h-2.8z"/></svg>',
  fight: '<svg viewBox="0 0 24 24"><path d="M7 3 3 7l3 3-3 3 2 2 3-3 3 3 2-2-3-3 3-3-4-4-2 2zM17 3l-6 6 2 2 2-2 4 4 2-2-4-4 2-2z"/></svg>',
  bags: '<svg viewBox="0 0 24 24"><path d="M9 3h6a2 2 0 0 1 2 2v2h2a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h2V5a2 2 0 0 1 2-2Zm0 4h6V5H9v2Z"/></svg>',
  error: '<svg viewBox="0 0 24 24"><path d="M1 21h22L12 2zm12-3h-2v-2h2zm0-4h-2v-4h2z"/></svg>',
};
iconSvg.tracker = iconSvg.error;

/* ===== Utility ===== */
function showToast(message) {
  toast.textContent = message;
  toast.style.display = "block";
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => (toast.style.display = "none"), 2800);
}

function setConnection(kind, state) {
  const dot = $(`${kind}Dot`);
  const label = $(`${kind}State`);
  if (!dot || !label) return;
  label.textContent = state;
  dot.classList.toggle("connected", state === "CONNECTED" || state === "LIVE");
  dot.classList.toggle("error", state === "DISCONNECTED" || state === "ERROR");
}

function setSession(state) {
  /* state: idle | loading | live | done */
  const pill = $("sessionPill");
  pill.className = `state-pill ${state}`;
  $("sessionState").textContent = { idle: "STANDBY", loading: "LOADING", live: "LIVE", done: "COMPLETE" }[state];
  document.body.classList.toggle("is-live", state === "live");
}

const pad = (n) => String(n).padStart(2, "0");
const clockStr = (d) => d.toLocaleTimeString("en-GB", { hour12: false });
function fmtVideoTime(s) {
  if (s === null || s === undefined) return null;
  return `${pad(Math.floor(s / 60))}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}
function formatAlertTime(iso) {
  if (!iso) return clockStr(new Date());
  try { return clockStr(new Date(iso)); } catch { return iso; }
}
function escapeHtml(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

/* ===== Sound (off by default) ===== */
function beep(module) {
  if (!soundOn) return;
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const freq = { fall: 880, fight: 660, bags: 520 }[module] || 440;
    [0, 0.18].forEach((delay) => {
      const o = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      o.type = "square";
      o.frequency.value = freq;
      g.gain.setValueAtTime(0.0001, audioCtx.currentTime + delay);
      g.gain.exponentialRampToValueAtTime(0.12, audioCtx.currentTime + delay + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + delay + 0.14);
      o.connect(g).connect(audioCtx.destination);
      o.start(audioCtx.currentTime + delay);
      o.stop(audioCtx.currentTime + delay + 0.16);
    });
  } catch { /* audio not available */ }
}
$("soundBtn").addEventListener("click", () => {
  soundOn = !soundOn;
  $("soundBtn").textContent = soundOn ? "🔊" : "🔇";
  if (soundOn) beep("bags");
});

/* ===== Session Reset ===== */
function resetSession() {
  alertList.innerHTML = "";
  const empty = document.createElement("div");
  empty.id = "emptyAlerts";
  empty.className = "empty-alerts";
  empty.innerHTML = '<svg viewBox="0 0 24 24"><path d="M12 2 4 5v6c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5l-8-3Z"/></svg>' +
    "<span>ALL CLEAR</span><small>Incidents will appear here in real time.</small>";
  alertList.appendChild(empty);

  alertCount = 0;
  eventCount.textContent = "0 EVENTS";
  eventCount.classList.remove("has");
  for (const k of Object.keys(counts)) { counts[k] = 0; kpiEl[k].textContent = "0"; }

  document.querySelectorAll(".status-row").forEach((row) => {
    row.classList.remove("alert-fall", "alert-fight", "alert-bags", "alert-error");
    row.querySelector(".status-value b").textContent = row.dataset.module === "tracker" ? "ACTIVE" : "READY";
  });
  setProgress(0);
}

/* ===== Alert Display ===== */
function addAlert(payload) {
  const type = payload?.type || "unknown";
  const detail = payload?.detail || "";
  const module = moduleMap[type] || "tracker";
  const title = titleMap[module] || "ALERT";

  const emptyMsg = $("emptyAlerts");
  if (emptyMsg) emptyMsg.remove();

  const conf = payload.confidence;
  const vt = fmtVideoTime(payload.video_time_s);
  const card = document.createElement("div");
  card.className = `alert-card ${module} fresh`;
  card.innerHTML = `
    <div class="alert-icon">${iconSvg[module] || iconSvg.error}</div>
    <div>
      <div class="alert-top">
        <span class="alert-type">${escapeHtml(title)}</span>
        <span class="alert-time">${escapeHtml(formatAlertTime(payload?.timestamp))}</span>
      </div>
      <div class="alert-detail">${escapeHtml(detail)}</div>
      <div class="alert-meta">
        ${vt ? `<span class="vt">▶ ${vt}</span>` : ""}
        ${conf !== undefined && conf !== null
          ? `<span>CONF ${Number(conf).toFixed(2)}</span><span class="conf"><span style="width:${Math.round(Math.min(1, Math.max(0, conf)) * 100)}%"></span></span>`
          : ""}
      </div>
    </div>`;
  alertList.prepend(card);
  setTimeout(() => card.classList.remove("fresh"), 2500);

  alertCount += 1;
  eventCount.textContent = `${alertCount} EVENT${alertCount === 1 ? "" : "S"}`;
  eventCount.classList.add("has");

  if (counts[module] !== undefined) {
    counts[module] += 1;
    kpiEl[module].textContent = counts[module];
    const kpi = document.querySelector(`.kpi[data-kpi="${module}"]`);
    kpi.classList.remove("bump"); void kpi.offsetWidth; kpi.classList.add("bump");
    setTimeout(() => kpi.classList.remove("bump"), 1800);
  }

  flashModule(module, title, detail);
  beep(module);
}

function flashModule(module, title, detail) {
  const row = document.querySelector(`.status-row[data-module="${module === "error" ? "tracker" : module}"]`);
  if (row) {
    row.classList.remove("alert-fall", "alert-fight", "alert-bags", "alert-error");
    void row.offsetWidth;
    row.classList.add(`alert-${module}`);
    const value = row.querySelector(".status-value b");
    value.textContent = "ALERT";
    clearTimeout(row._t);
    row._t = setTimeout(() => {
      row.classList.remove("alert-fall", "alert-fight", "alert-bags", "alert-error");
      value.textContent = row.dataset.module === "tracker" ? "ACTIVE" : "READY";
    }, 3500);
  }

  /* subtle cue: video corners turn red briefly */
  document.body.classList.add("has-alert");
  clearTimeout(flashModule.t);
  flashModule.t = setTimeout(() => document.body.classList.remove("has-alert"), 3500);
}

/* ===== WebSocket ===== */
function connectWebSocket() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${scheme}://${location.host}/ws/alerts`);
  ws.onopen = () => setConnection("ws", "CONNECTED");
  ws.onmessage = (event) => {
    try { addAlert(JSON.parse(event.data)); } catch (e) { console.error("[WS] parse error:", e); }
  };
  ws.onclose = () => { setConnection("ws", "ERROR"); setTimeout(connectWebSocket, 1800); };
  ws.onerror = () => setConnection("ws", "ERROR");
}

/* ===== Progress / status polling ===== */
function setProgress(p) {
  const v = Math.max(0, Math.min(100, p));
  $("progressBar").style.width = `${v}%`;
  $("progressText").textContent = `${Math.round(v)}%`;
}

function startPolling() {
  clearInterval(statusTimer);
  lastPoll = null;
  statusTimer = setInterval(async () => {
    try {
      const s = await (await fetch("/debug/status")).json();
      if (!s.active) return;
      const now = performance.now();
      if (lastPoll && s.processed_frames >= lastPoll.frames) {
        const fps = (s.processed_frames - lastPoll.frames) / ((now - lastPoll.t) / 1000);
        if (s.running) $("fpsValue").textContent = fps.toFixed(0);
      }
      lastPoll = { t: now, frames: s.processed_frames };
      if (s.processed_frames > 0 && $("sessionState").textContent === "LOADING") {
        setSession("live");
        setConnection("stream", "LIVE");
      }
      if (s.total_frames) setProgress((100 * s.processed_frames) / s.total_frames);
      if (!s.running && s.processed_frames > 0) finishSession();
    } catch { /* server busy */ }
  }, 1000);
}

function finishSession() {
  clearInterval(statusTimer);
  setProgress(100);
  setSession("done");
  setConnection("stream", "DISCONNECTED");
  $("fpsValue").textContent = "0";
  sessionStart = null;   /* last frame stays on screen; no end overlay */
}

/* ===== API Calls ===== */
async function uploadVideo() {
  const file = videoInput.files?.[0];
  if (!file) { showToast("Choose a video first."); return; }
  const form = new FormData();
  form.append("file", file);
  startBtn.disabled = true;
  filename.textContent = `Uploading ${file.name}…`;
  try {
    const res = await fetch("/upload", { method: "POST", body: form });
    if (!res.ok) throw new Error(`Upload failed (${res.status})`);
    const data = await res.json();
    videoId = data.video_id ?? data.id;
    setLoaded(file.name, data);
    showToast("Video uploaded. Ready to monitor.");
  } catch (err) {
    showToast(err.message);
    filename.textContent = file.name;
  } finally {
    startBtn.disabled = false;
  }
}

function setLoaded(name, meta) {
  videoMeta = meta || null;
  filename.textContent = name;
  $("sourceName").textContent = name.toUpperCase();
  if (meta && meta.duration_s) {
    $("fileMeta").textContent = `${meta.resolution} • ${meta.fps} fps • ${meta.duration_s.toFixed(1)} s • ${meta.size_mb} MB`;
    $("resChip").textContent = meta.resolution;
  }
}

async function startMonitoring() {
  if (!videoId) {
    await uploadVideo();
    if (!videoId) return;
  }
  try {
    const res = await fetch(`/start/${encodeURIComponent(videoId)}`, { method: "POST" });
    if (!res.ok) throw new Error(`Start failed (${res.status})`);
    resetSession();
    setSession("loading");
    sessionStart = Date.now();
    videoFeed.src = `/stream/${encodeURIComponent(videoId)}?t=${Date.now()}`;
    videoFeed.style.display = "block";
    placeholder.style.display = "none";
    setConnection("stream", "CONNECTED");
    startPolling();
    showToast("Monitoring started.");
  } catch (err) {
    showToast(err.message);
    setConnection("stream", "ERROR");
  }
}

async function stopMonitoring() {
  try {
    const res = await fetch("/stop", { method: "POST" });
    if (!res.ok) throw new Error(`Stop failed (${res.status})`);
    clearInterval(statusTimer);
    videoFeed.removeAttribute("src");
    videoFeed.style.display = "none";
    placeholder.style.display = "grid";
    setConnection("stream", "DISCONNECTED");
    setSession("idle");
    $("fpsValue").textContent = "0";
    sessionStart = null;
    showToast("Monitoring stopped.");
  } catch (err) {
    showToast(err.message);
  }
}

/* ===== File selection: button + drag & drop ===== */
videoInput.addEventListener("change", () => {
  const file = videoInput.files?.[0];
  videoId = null;
  if (file) {
    filename.textContent = file.name;
    $("sourceName").textContent = file.name.toUpperCase();
    $("fileMeta").textContent = `${(file.size / 1048576).toFixed(1)} MB • ready to upload`;
  } else {
    filename.textContent = "No video selected";
  }
});

["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => {
  e.preventDefault();
  stage.classList.add("dragging");
}));
["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => {
  e.preventDefault();
  if (ev === "dragleave" && stage.contains(e.relatedTarget)) return;
  stage.classList.remove("dragging");
}));
stage.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (!file.type.startsWith("video/") && !/\.(mp4|avi|mov|mkv)$/i.test(file.name)) {
    showToast("That is not a video file.");
    return;
  }
  const dt = new DataTransfer();
  dt.items.add(file);
  videoInput.files = dt.files;
  videoInput.dispatchEvent(new Event("change"));
  uploadVideo();
});

startBtn.addEventListener("click", startMonitoring);
stopBtn.addEventListener("click", stopMonitoring);

/* ===== Clock, session timer, system info ===== */
setInterval(() => {
  $("clock").textContent = clockStr(new Date());
  if (sessionStart) {
    const s = Math.floor((Date.now() - sessionStart) / 1000);
    $("sessionTimer").textContent = `${pad(Math.floor(s / 60))}:${pad(s % 60)}`;
  }
}, 500);

async function loadInfo() {
  try {
    const i = await (await fetch("/info")).json();
    $("stackInfo").textContent = `${i.pose_model.replace(".pt", "").toUpperCase()} • FALL:${i.fall_logic.toUpperCase()} • FIGHT:${i.fight_input.toUpperCase()}`;
  } catch { /* older backend without /info */ }
}

setSession("idle");
loadInfo();
connectWebSocket();
