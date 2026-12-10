"use strict";
const TOKEN = window.NYXORA_TOKEN;
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const shell = window.nyxoraShell || null; // provided by the desktop shell (Electron preload)

const STEMS = {
  vocals: ["vocals", "instrumental"],
  speech: ["speech", "background"],
  stems: ["vocals", "drums", "bass", "guitar", "piano", "other", "instrumental"],
  tools: ["mix"],
  restore: ["restored"],
};
const VIDEO_EXT = /\.(mp4|mkv|mov|avi|webm|m4v|wmv|flv|mpg|mpeg|ts|3gp)$/i;
const POST_NUM = ["bass_db", "speed", "reverb_mix", "reverb_decay", "denoise", "normalize_target", "vocal_dry", "texture"];
const POST_BOOL = ["keep_pitch", "dereverb", "residual_cleanup", "trim_silence", "remove_silence", "refine"];

let info = null, settings = null, presetName = "custom";
let files = [], selected = null, jobs = [], paused = false;

async function api(path, opts = {}) {
  if (window.NyxLocal) return window.NyxLocal.request(path, opts); // phones: on-device engine, same API
  const headers = { "x-nyxora-token": TOKEN, ...(opts.body && !(opts.body instanceof FormData) ? { "content-type": "application/json" } : {}) };
  const res = await fetch(path, { ...opts, headers, body: opts.body && !(opts.body instanceof FormData) ? JSON.stringify(opts.body) : opts.body });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch { }
    throw new Error(msg);
  }
  return (res.headers.get("content-type") || "").includes("json") ? res.json() : res.text();
}
const media = (url) => (url.startsWith("blob:") ? url : `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(TOKEN)}`);

// Engine error texts that the UI has translations for.
const ERR_TEXT = { "The file could not be read": "err_unreadable", "The file contains no audio": "err_empty",
  "The file no longer exists": "err_missing", "Not enough memory": "err_memory",
  "FFmpeg (the video engine) was not found": "err_ffmpeg_missing", "FFmpeg (the video engine) is damaged": "err_ffmpeg_broken",
  "This file has no picture": "err_novideo", "The video could not be decoded": "err_decode", "The video could not be written": "err_encode",
  "The video contains no frames": "err_decode" };
function tErr(msg) {
  const hit = Object.keys(ERR_TEXT).find((k) => String(msg).startsWith(k));
  return hit ? t(ERR_TEXT[hit], msg) : msg;
}

function toast(msg, ms = 2600) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), ms);
}
const fmtTime = (s) => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

// ---------------------------------------------------------------- i18n
// The engine reports notes and progress in English; translate the known ones.
function tNote(n) {
  let m;
  if (n.startsWith("Quality Pack is not installed")) return t("note_qp");
  if ((m = n.match(/^'(.+)' has no meaningful signal/))) return `${ts(m[1])} ${t("note_empty")}`;
  if (n.startsWith("De-reverb needs the Quality Pack")) return t("note_dereverb");
  if ((m = n.match(/^Ensemble: (.+)$/))) return `${t("note_ensemble")} ${m[1]}`;
  if (n.startsWith("Residual vocal cleanup")) return t("note_residual");
  if (n.startsWith("The GPU ran out of memory")) return t("note_gpu_fallback");
  if (n.startsWith("Deep refine needs")) return t("note_refine_qp");
  if (n.startsWith("Skipped: ")) return t("note_extra_skipped");
  if ((m = n.match(/^Deep refine: second look by (\S+?),/))) return `${t("note_refine")} (${m[1]})`;
  if (n.startsWith("Instrumental texture protection")) return t("note_texture");
  if (n.startsWith("Multi-stem separation (drums")) return t("note_mobile_stems");
  if (n.startsWith("De-reverb is available in the desktop app")) return t("note_mobile_dereverb");
  if ((m = n.match(/^Vocal character: (\d+)%/))) return `${t("vocal_char")}: ${m[1]}% ${t("vc_dry")}`;
  // Restore & HD
  if ((m = n.match(/^Restore: (\d+) clipped spots/))) return t("rn_clipped").replace("{n}", m[1]);
  if ((m = n.match(/^Restore: (\d+) clicks removed/))) return t("rn_clicks").replace("{n}", m[1]);
  if ((m = n.match(/^Restore: mains hum removed \((\d+) Hz\)/))) return t("rn_hum").replace("{n}", m[1]);
  if ((m = n.match(/^Restore: background noise lowered by (\d+) dB/))) return t("rn_noise").replace("{n}", m[1]);
  if (n.startsWith("Restore: room echo reduced")) return t("rn_room");
  if ((m = n.match(/^Restore: muffled sound opened up \(\+([\d.]+) dB/))) return t("rn_bright").replace("{n}", m[1]);
  if ((m = n.match(/^Restore: missing highs rebuilt above ([\d.]+) kHz/))) return t("rn_air").replace("{n}", m[1]);
  if (n.startsWith("Restore: no damage found")) return t("rn_none");
  if (n.startsWith("Restore: Quality Pack models used")) return t("rn_neural");
  if ((m = n.match(/^Video: (\d+x\d+) -> (\d+x\d+)( \(AI\))?/))) return `${t("rn_video")}: ${m[1]} → ${m[2]}${m[3] ? " · " + t("rn_ai") : ""}`;
  if (n.startsWith("Video: already")) return t("rn_already_hd");
  if (n.startsWith("Video: this video has no sound")) return t("rn_no_sound");
  if (n.startsWith("Video: this picture format cannot go into MP4")) return t("rn_mkv");
  if (n.startsWith("Video: AI upscaling needs the Quality Pack")) return t("rn_ai_pack");
  if (n.startsWith("Video: AI upscaling needs a graphics card")) return t("rn_ai_gpu");
  if (n.startsWith("Video: the graphics card ran out of memory")) return t("rn_ai_oom");
  if (n.startsWith("Video: the AI upscaling model could not") || n.startsWith("Video: AI upscaling could not start")) return t("rn_ai_failed");
  return n;
}
function tMsg(msg) {
  let m;
  if ((m = msg.match(/^video (\d+)\/(\d+)$/))) return `${t("msg_video", "Picture")} (${m[1]}/${m[2]})`;
  if (msg.startsWith("restoring")) return t("msg_restoring", "Repairing the sound") + "…";
  if (msg === "saving video" || msg === "video done") return t("msg_saving_video", "Writing the video") + "…";
  if (msg.startsWith("loading")) return t("msg_loading") + "…";
  if (msg === "separating" || msg.startsWith("chunk")) return t("msg_separating") + (msg.startsWith("chunk") ? ` (${msg.slice(6)})` : "…");
  if (msg === "separation finished") return t("msg_finished");
  if ((m = msg.match(/^saved (.+)$/))) return `${t("msg_saved")}: ${ts(m[1])}`;
  if (["done", "failed", "cancelled"].includes(msg)) return t(msg);
  return msg;
}
function applyLang() {
  $$("[data-i18n]").forEach((el) => {
    if (!el.dataset.en) el.dataset.en = el.textContent;
    el.textContent = t(el.dataset.i18n, el.dataset.en);
  });
  const lang = currentLang();
  document.documentElement.lang = lang;
  document.documentElement.dir = LANGS.find((l) => l.code === lang)?.rtl ? "rtl" : "ltr";
  if (info) { renderPresets(); refreshModels(); showVal($("#speed")); showVal($("#vocal_dry")); showVal($("#texture")); }
  if (info && info.hardware && info.hardware.compute) showDevice(info.hardware);
  if (settings) scheduleEstimate();
  renderStems(); renderJobs(); renderAbButtons();
  $("#btnPause").textContent = paused ? t("resume", "Resume") : t("pause", "Pause");
}

// ---------------------------------------------------------------- settings UI
const icon = (name) => `<svg class="ic" aria-hidden="true"><use href="#i-${name}"/></svg>`;

// structuredClone is missing in older Android WebViews; settings are plain JSON anyway.
const clone = (o) => JSON.parse(JSON.stringify(o));

// Step 1 is one list of tasks in plain words. A task is a preset (or a bare workflow), so presets, workflows and
// everything the engine does stay exactly as before; the list only decides what the user sees first.
const TASKS = [
  { id: "split", icon: "mic", workflow: "vocals", stems: ["vocals", "instrumental"] },
  { id: "karaoke", icon: "note", preset: "pure-instrumental" },
  { id: "vocal", icon: "spark", preset: "clean-vocals" },
  { id: "speech", icon: "chat", preset: "podcast-clarity" },
  { id: "restore", icon: "hd", workflow: "restore", stems: ["restored"], desktop: true },
  { id: "stems", icon: "layers", preset: "all-stems", desktop: true },
  { id: "slowed", icon: "moon", preset: "slowed-reverb" },
  { id: "bass", icon: "speaker", preset: "bass-boost" },
  { id: "fast", icon: "forward", preset: "nightcore" },
  { id: "effects", icon: "sliders", workflow: "tools", stems: ["mix"] },
];
const TASK_EN = {
  split: ["Split vocals and music", "Two files: the voice and the instrumental"],
  karaoke: ["Instrumental only (karaoke)", "Removes the voice, keeps the music"],
  vocal: ["Clean vocals only", "Just the voice, cleaned up"],
  speech: ["Clear up speech", "Podcasts and videos: voice forward, music and noise down"],
  restore: ["Restore & HD upscale", "Repairs damaged sound and turns low-resolution videos into HD"],
  stems: ["Every instrument", "Vocals, drums, bass, guitar, piano and the rest as separate files"],
  slowed: ["Slowed + reverb", "Slower, with a spacious echo"],
  bass: ["Bass boost", "Stronger low end"],
  fast: ["Speed up", "Faster and higher (nightcore)"],
  effects: ["Effects only", "Pick your own effects in Advanced settings"],
};
const taskAvailable = (tk) => !(tk.desktop && window.NyxLocal) && (!tk.preset || info.presets[tk.preset])
  && (!tk.workflow || info.workflows.includes(tk.workflow));
// Which task matches the current settings: the preset if one is applied, otherwise the workflow.
function currentTask() {
  const byPreset = TASKS.find((tk) => tk.preset && tk.preset === presetName);
  if (byPreset) return byPreset;
  const id = { vocals: "split", speech: "speech", stems: "stems", tools: "effects", restore: "restore" }[settings.workflow];
  return TASKS.find((tk) => tk.id === id) || TASKS[0];
}

function renderTasks() {
  const box = $("#tasks");
  box.innerHTML = "";
  const cur = currentTask();
  for (const tk of TASKS.filter(taskAvailable)) {
    const b = document.createElement("button");
    const on = tk === cur;
    b.className = "task" + (on ? " on" : "");
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(on));
    b.dataset.task = tk.id;
    b.innerHTML = `<span class="task-ic">${icon(tk.icon)}</span><span class="task-txt"><b></b><small></small></span><span class="task-dot"></span>`;
    b.querySelector("b").textContent = t("task_" + tk.id, TASK_EN[tk.id][0]);
    b.querySelector("small").textContent = t("taskd_" + tk.id, TASK_EN[tk.id][1]);
    b.onclick = () => applyTask(tk);
    box.appendChild(b);
  }
  updateSummaries();
}
const renderPresets = renderTasks; // older call sites

function applyTask(tk) {
  if (tk.preset) return applyPreset(tk.preset);
  const base = clone(info.defaults);
  settings = { ...base, workflow: tk.workflow, stems: tk.stems.slice(), mode: settings.mode, output_dir: settings.output_dir,
    naming: settings.naming, export: settings.export, preset: "custom", restore: settings.restore || base.restore };
  presetName = "custom";
  if (tk.workflow === "tools") { $("#g-advanced").open = true; $("#g-effects").open = true; } // effects are the point here
  syncControls();
  renderTasks();
}

// One-line summary of each category, shown in its header (useful when the card is collapsed).
function updateSummaries() {
  if (!settings || !info) return;
  const set = (id, text, on = false) => { const el = $("#" + id); el.textContent = text; el.classList.toggle("on", on); };
  $("#modeHint").textContent = t((settings.workflow === "restore" ? "mhr_" : "mh_") + settings.mode, "");
  updateRestoreUi();
  const p = settings.post;
  set("sumOutputs", settings.workflow === "tools" ? "" : settings.stems.map(ts).join(" + "));
  const active = [p.bass_db > 0, Math.abs(p.speed - 1) > 1e-6, p.reverb_mix > 0, p.denoise > 0, p.dereverb, p.residual_cleanup,
    p.trim_silence, p.remove_silence, p.normalize !== "off"].filter(Boolean).length;
  set("sumFx", active ? `${active} ${t("fx_active", "active")}` : t("off", "Off"), active > 0);
  const bits = settings.export.bit_depth === "source" ? "" : ` · ${settings.export.bit_depth === "float" ? "32f" : settings.export.bit_depth + "-bit"}`;
  set("sumExport", `${String(settings.export.format).toUpperCase()}${bits}`);
  const refineOn = [p.refine, p.vocal_dry > 0, p.texture > 0].filter(Boolean).length;
  set("sumRefine", refineOn ? `${refineOn} ${t("fx_active", "active")}` : t("off", "Off"), refineOn > 0);
  // The advanced card says whether anything in it differs from what the task set.
  const changed = presetName === "custom" && !!currentTask().preset;
  const n = active + ($("#g-refine").hidden ? 0 : refineOn);
  set("sumAdv", changed ? t("adv_changed", "Changed") : n ? `${n} ${t("fx_active", "active")}` : "", changed || n > 0);
  saveSettings();
  scheduleEstimate();
}

// ---------------------------------------------------------------- settings memory
// The current settings are kept in the browser storage and restored at the next start.
let saveTimer;
function saveSettings() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try { localStorage.setItem("nyx-settings", JSON.stringify({ v: 1, preset: presetName, settings })); } catch { }
  }, 300);
}
function restoreSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem("nyx-settings") || "null");
    if (!saved || !saved.settings) return;
    const d = clone(info.defaults), s = saved.settings;
    // Merge into the current defaults: fields added in newer versions keep their default value.
    const pick = (base, src) => Object.fromEntries(Object.keys(base).map((k) => [k, src && k in src && typeof src[k] === typeof base[k] ? src[k] : base[k]]));
    settings = { ...pick(d, s), post: pick(d.post, s.post), export: pick(d.export, s.export),
      stems: Array.isArray(s.stems) ? s.stems : d.stems, output_dir: s.output_dir || null, model: d.model };
    if (d.restore) settings.restore = pick(d.restore, s.restore);
    if (!info.workflows.includes(settings.workflow)) settings.workflow = d.workflow;
    if (!info.modes.includes(settings.mode)) settings.mode = d.mode;
    if (!info.formats.includes(settings.export.format)) settings.export.format = d.export.format;
    if (window.NyxLocal && settings.workflow === "stems") settings.workflow = "vocals"; // phones: two stems only
    presetName = saved.preset in info.presets && !(window.NyxLocal && saved.preset === "all-stems") ? saved.preset : "custom";
  } catch { settings = clone(info.defaults); }
}

// ---------------------------------------------------------------- compute device + time estimate
function showDevice(h) {
  const c = h && h.compute, el = $("#device");
  if (!c) return;
  const name = h.best && h.best.kind !== "cpu" ? h.best.name : "";
  const text = { gpu: `${t("dev_gpu", "GPU: fast mode")} · ${name}`, cpu: t("dev_cpu", "CPU mode: full quality, takes longer"),
    gpu_needs_pack: `${t("dev_gpu_pack", "GPU found: install the Quality Pack to use it")} · ${name}`,
    gpu_low_memory: `${t("dev_gpu_low", "GPU memory is too small: CPU mode, full quality")} · ${name}` }[c.reason];
  $("#deviceText").textContent = text || c.device.toUpperCase();
  el.classList.toggle("gpu", c.reason === "gpu");
  el.classList.toggle("warn", c.reason === "gpu_needs_pack" || c.reason === "gpu_low_memory");
  el.hidden = false;
}

let estTimer, estSeq = 0;
function scheduleEstimate() {
  clearTimeout(estTimer);
  estTimer = setTimeout(updateEstimate, 400);
}
async function updateEstimate() {
  const el = $("#estimate");
  const durations = files.map((f) => f.duration || 0);
  if (!durations.some((d) => d > 0) || !settings) { el.hidden = true; return; }
  const seq = ++estSeq;
  try {
    const videos = files.map((f) => (f.video ? { ...f.video, has_audio: !f.no_audio } : null));
    const r = await api("/api/estimate", { method: "POST", body: { durations, videos, settings, preset: "custom" } });
    if (seq !== estSeq) return;
    const dev = r.device === "cpu" ? "CPU" : r.device ? "GPU" : "";
    $("#estimateText").textContent = `${t("est_time", "Estimated time")}: ≈ ${fmtTime(r.seconds)}${dev ? " · " + dev : ""}`;
    el.hidden = false;
  } catch { el.hidden = true; } // older engine or the on-device phone engine: no estimate
}

// Remember which category cards the user collapsed.
function bindGroups() {
  const saved = JSON.parse(localStorage.getItem("nyx-groups") || "{}");
  $$(".settings details.group[id]").forEach((d) => {
    if (d.id in saved) d.open = saved[d.id];
    d.addEventListener("toggle", () => {
      const s = JSON.parse(localStorage.getItem("nyx-groups") || "{}");
      s[d.id] = d.open;
      localStorage.setItem("nyx-groups", JSON.stringify(s));
    });
  });
  // Any change inside the settings refreshes the header summaries.
  const refresh = () => requestAnimationFrame(updateSummaries);
  $(".settings").addEventListener("input", refresh);
  $(".settings").addEventListener("change", refresh);
  $(".settings").addEventListener("click", refresh);
}

function applyPreset(id) {
  presetName = id;
  const p = clone(info.presets[id].settings);
  const base = clone(info.defaults);
  settings = { ...base, ...p, post: { ...base.post, ...(p.post || {}) }, export: { ...base.export, ...(p.export || {}) }, output_dir: settings.output_dir, naming: settings.naming, preset: id };
  syncControls();
  renderPresets();
}

function markCustom() {
  if (presetName !== "custom") { presetName = "custom"; settings.preset = "custom"; renderPresets(); }
}

function renderStems() {
  if (!settings) return;
  const box = $("#stems");
  box.innerHTML = "";
  for (const s of STEMS[settings.workflow]) {
    if (settings.workflow === "tools") break;
    const l = document.createElement("label");
    l.className = "check";
    l.innerHTML = `<input type="checkbox" ${settings.stems.includes(s) ? "checked" : ""}><span>${ts(s)}</span>`;
    l.classList.toggle("on", settings.stems.includes(s)); // a class, not :has(), so older Android WebViews show it too
    l.querySelector("input").onchange = (e) => {
      settings.stems = e.target.checked ? [...new Set([...settings.stems, s])] : settings.stems.filter((x) => x !== s);
      l.classList.toggle("on", e.target.checked);
      markCustom();
    };
    box.appendChild(l);
  }
}

function syncControls() {
  $$("#mode button").forEach((b) => b.classList.toggle("on", b.dataset.v === settings.mode));
  $("#modeSec").hidden = settings.workflow === "tools"; // audio tools have no separation quality or stems
  $("#g-outputs").hidden = ["tools", "restore"].includes(settings.workflow);
  $("#g-restore").hidden = settings.workflow !== "restore";
  if (settings.workflow === "restore") {
    const r = settings.restore;
    $$("#rs_target button").forEach((b) => b.classList.toggle("on", b.dataset.v === r.target));
    for (const k of ["strength", "natural"]) { $("#rs_" + k).value = r[k]; showVal($("#rs_" + k)); }
    $("#rs_height").value = String(r.height);
    $("#rs_format").value = r.video_format;
    loadRestoreStatus();
  }
  // Phones: no neural de-reverb, so the switch is not offered there.
  $("#dereverb").closest("label").hidden = !!window.NyxLocal;
  // Refine layers work on a vocal/instrumental pair; the phone engine does not have them.
  $("#g-refine").hidden = !["vocals", "speech"].includes(settings.workflow) || !!window.NyxLocal;
  const valid = STEMS[settings.workflow];
  settings.stems = (settings.stems || []).filter((s) => valid.includes(s));
  if (!settings.stems.length) settings.stems = settings.workflow === "tools" ? ["mix"] : valid.slice(0, 2);
  renderStems();
  for (const k of POST_NUM) { const el = $("#" + k); el.value = settings.post[k]; showVal(el); }
  for (const k of POST_BOOL) $("#" + k).checked = !!settings.post[k];
  $("#normalize").value = settings.post.normalize;
  $("#format").value = settings.export.format;
  $("#bit_depth").value = String(settings.export.bit_depth);
  $("#sample_rate").value = String(settings.export.sample_rate);
  $("#naming").value = settings.naming;
  $("#output_dir").value = settings.output_dir || info.output_dir;
  $("#skip_empty").checked = settings.skip_empty;
  updateNaming();
  updateSummaries();
}

function showVal(el) {
  const v = parseFloat(el.value);
  if (el.type === "range") el.style.setProperty("--p", `${((v - el.min) / (el.max - el.min)) * 100}%`);
  const out = el.parentElement.querySelector("output");
  if (!out) return;
  if (el.id === "vocal_dry") { out.textContent = v === 0 ? t("vc_natural", "Natural") : `${Math.round(v * 100)}%`; return; }
  out.textContent = el.id === "speed" ? `${v.toFixed(2)}×` : el.id === "bass_db" ? `+${v} dB` : el.id.startsWith("reverb_decay") ? `${v}s` : v === 0 ? t("off", "Off") : Math.round(v * 100) + "%";
}

let namingTimer;
function updateNaming() {
  clearTimeout(namingTimer);
  namingTimer = setTimeout(async () => {
    const r = await api("/api/naming/preview", { method: "POST", body: { template: $("#naming").value } });
    $("#namingEx").textContent = (r.valid ? "→ " : "⚠ {" + r.unknown.join("}, {") + "} · ") + r.example + "." + settings.export.format.replace("alac", "m4a");
    $("#namingEx").title = "{" + info.naming_variables.join("} {") + "}";
  }, 200);
}

function bindControls() {
  $$("#mode button").forEach((b) => (b.onclick = () => { settings.mode = b.dataset.v; markCustom(); syncControls(); }));
  for (const k of POST_NUM) $("#" + k).oninput = (e) => { settings.post[k] = parseFloat(e.target.value); showVal(e.target); markCustom(); };
  for (const k of POST_BOOL) $("#" + k).onchange = (e) => { settings.post[k] = e.target.checked; markCustom(); };
  $("#normalize").onchange = (e) => {
    settings.post.normalize = e.target.value;
    settings.post.normalize_target = e.target.value === "peak" ? -1 : -14;
    $("#normalize_target").value = settings.post.normalize_target;
    markCustom();
  };
  $("#format").innerHTML = info.formats.map((f) => `<option value="${f}">${f.toUpperCase()}</option>`).join("");
  $("#format").onchange = (e) => { settings.export.format = e.target.value; updateNaming(); };
  $("#bit_depth").onchange = (e) => (settings.export.bit_depth = e.target.value);
  $("#sample_rate").onchange = (e) => (settings.export.sample_rate = e.target.value === "source" ? "source" : parseInt(e.target.value, 10));
  $("#naming").oninput = (e) => { settings.naming = e.target.value; updateNaming(); };
  $("#output_dir").onchange = (e) => (settings.output_dir = e.target.value.trim() || null);
  $("#skip_empty").onchange = (e) => (settings.skip_empty = e.target.checked);
  // Restore & HD
  $$("#rs_target button").forEach((b) => (b.onclick = () => {
    settings.restore.target = b.dataset.v;
    $$("#rs_target button").forEach((x) => x.classList.toggle("on", x === b));
    updateSummaries();
  }));
  for (const k of ["strength", "natural"]) $("#rs_" + k).oninput = (e) => { settings.restore[k] = parseFloat(e.target.value); showVal(e.target); };
  $("#rs_height").onchange = (e) => (settings.restore.height = parseInt(e.target.value, 10));
  $("#rs_format").onchange = (e) => (settings.restore.video_format = e.target.value);
  $("#btnStill").onclick = renderStill;
  $("#vcSplit").oninput = (e) => setSplit(e.target.value);
}

// ---------------------------------------------------------------- restore & HD
let rsStatus = null, rsStatusAt = 0;
async function loadRestoreStatus(force = false) {
  if (window.NyxLocal || (!force && rsStatus && Date.now() - rsStatusAt < 60000)) return updateRestoreUi();
  try { rsStatus = await api("/api/restore/status"); rsStatusAt = Date.now(); } catch { rsStatus = null; }
  updateRestoreUi();
}
const selectedFile = () => files.find((f) => f.path === selected);
function updateRestoreUi() {
  if (!settings || settings.workflow !== "restore") { $("#vcmp").hidden = true; return; }
  const r = settings.restore, video = r.target !== "audio";
  $("#rsTargetHint").textContent = t("rs_hint_" + r.target, "");
  $("#rsVideo").hidden = !video;
  const s = rsStatus;
  // Engine line: what will encode the video, and the one thing that would make it faster or better.
  let warn = "", fix = null;
  if (s) {
    const enc = s.encoder && s.encoder !== "libx264" ? `${t("rs_enc_gpu", "GPU encoding")} (${s.encoder.replace("h264_", "").toUpperCase()})` : t("rs_enc_cpu", "CPU encoding (x264)");
    $("#rsStatusText").textContent = s.ffmpeg.ok ? `${t("rs_engine", "Video engine")}: ${s.ffmpeg.version.replace("ffmpeg version ", "FFmpeg ").split("-")[0]} · ${enc}` : "";
    $("#rsStatus").hidden = !video || !s.ffmpeg.ok;
    if (video && !s.ffmpeg.ok) warn = t(s.ffmpeg.error === "ffmpeg_missing" ? "err_ffmpeg_missing" : "err_ffmpeg_broken");
    else if (video && settings.mode === "max" && !s.ai.ready) {
      warn = t(s.ai.reason === "needs_pack" ? "rs_ai_pack" : "rs_ai_gpu");
      if (s.ai.reason === "needs_pack") fix = [t("qp_install", "Install"), () => $("#qp").click()];
    } else if (video && s.encoder_hint === "driver") warn = t("rs_driver", "");
  }
  $("#rsWarnText").textContent = warn;
  $("#rsWarn").hidden = !warn;
  $("#rsFix").hidden = !fix;
  if (fix) { $("#rsFix").textContent = fix[0]; $("#rsFix").onclick = fix[1]; }
  const f = selectedFile();
  $("#vcmp").hidden = !(video && f && f.video);
}

async function renderStill() {
  const f = selectedFile();
  if (!f || !f.video) return;
  const at = Math.min(parseFloat($("#abStart").value) || 0, Math.max(0, (f.duration || 1) - 0.2));
  $("#btnStill").disabled = true;
  $("#vcInfo").textContent = t("vc_busy", "Preparing the frame…");
  try {
    const r = await api("/api/restore/still", { method: "POST", body: { source: f.path, at, settings, preset: "custom" } });
    const load = (img, url) => new Promise((ok) => { img.onload = img.onerror = ok; img.src = media(url); });
    await Promise.all([load($("#vcBefore"), r.urls.before), load($("#vcAfter"), r.urls.after)]);
    $("#vcView").hidden = false;
    $("#vcView").style.aspectRatio = `${r.width} / ${r.height}`;
    setSplit($("#vcSplit").value);
    $("#vcInfo").textContent = `${fmtTime(r.at)} · ${r.source[0]}×${r.source[1]} → ${r.width}×${r.height}${r.ai ? " · " + t("rn_ai", "AI") : ""}`
      + (r.notes.length ? " · " + r.notes.map(tNote).join(" ") : "");
  } catch (e) { $("#vcInfo").textContent = tErr(e.message); }
  $("#btnStill").disabled = false;
}
function setSplit(v) {
  $("#vcAfterWrap").style.clipPath = `inset(0 0 0 ${v}%)`;
  $("#vcLine").style.left = `${v}%`;
}

// ---------------------------------------------------------------- files
async function addFiles(list) {
  for (const f of list) {
    let path = shell && shell.pathFor ? shell.pathFor(f) : null;
    try {
      if (!path) {
        toast(`${t("uploading", "Uploading")} ${f.name}…`);
        const fd = new FormData();
        fd.append("file", f, f.name);
        path = (await api("/api/upload", { method: "POST", body: fd })).path;
      }
      const meta = await api("/api/probe", { method: "POST", body: { source: path } });
      files.push({ path, name: f.name, ...meta });
      if (!selected) selected = path;
    } catch (e) { toast(`${f.name}: ${tErr(e.message)}`, 5000); }
  }
  renderFiles();
}

function renderFiles() {
  const ul = $("#files");
  ul.innerHTML = "";
  for (const f of files) {
    const li = document.createElement("li");
    li.classList.toggle("sel", f.path === selected);
    const bits = (f.subtype || "").replace("PCM_", "") + (f.subtype?.startsWith("PCM") ? "-bit" : "");
    const v = f.video;
    const meta = v ? `${fmtTime(f.duration)} · ${v.display_width || v.width}×${v.height} · ${Math.round(v.fps * 100) / 100} fps${f.no_audio ? " · " + t("no_sound", "no sound") : ""}`
      : `${fmtTime(f.duration)} · ${(f.sr / 1000).toFixed(1)} kHz · ${bits} · ${f.channels}ch`;
    li.innerHTML = `<span class="fi">${icon(v ? "film" : "wave")}</span>
      <span class="fn"><b title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</b><span class="meta">${meta}</span></span>
      ${f.no_audio ? "" : `<button class="ghost ed-open" data-i18n-title="ed_open">${icon("scissors")}<span>${t("ed_open", "Edit")}</span></button>`}
      <button class="ghost rm" title="Remove" aria-label="Remove">${icon("x")}</button>`;
    li.onclick = () => { selected = f.path; renderFiles(); };
    const ed = li.querySelector(".ed-open");
    if (ed) ed.onclick = (e) => { e.stopPropagation(); window.NyxEditor.open(f.path, f.name, f.duration); };
    li.querySelector(".rm").onclick = (e) => { e.stopPropagation(); files = files.filter((x) => x !== f); if (selected === f.path) selected = files[0]?.path || null; renderFiles(); };
    ul.appendChild(li);
  }
  $("#fileCount").textContent = files.length;
  $("#fileCount").hidden = !files.length;
  $("#filesEmpty").hidden = files.length > 0;
  document.body.classList.toggle("has-files", files.length > 0); // phones: pins "Add to queue" to the bottom
  scheduleEstimate();
  updateRestoreUi();
}
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function bindDrop() {
  const drop = $("#drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles([...e.dataTransfer.files]));
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => { e.preventDefault(); if (!drop.contains(e.target)) addFiles([...e.dataTransfer.files]); });
  $("#picker").onchange = (e) => { addFiles([...e.target.files]); e.target.value = ""; };
  $("#btnQueue").onclick = async () => {
    if (!files.length) return toast(t("no_files", "Add a file first"));
    try {
      await api("/api/jobs", { method: "POST", body: { sources: files.map((f) => f.path), settings, preset: "custom" } });
      toast(`${files.length} ${t("added", "added to the queue")}`);
    } catch (e) { toast(e.message, 5000); }
  };
}

// ---------------------------------------------------------------- queue
function renderJobs() {
  const ul = $("#jobs");
  if (!ul) return;
  ul.innerHTML = "";
  for (const j of jobs) {
    const li = document.createElement("li");
    li.className = `job ${j.state}${j.paused ? " paused" : ""}`;
    li.draggable = j.state === "queued";
    li.dataset.id = j.id;
    const eta = j.state === "running" && j.eta != null ? ` · ${t("eta", "left")} ${fmtTime(j.eta)}` : "";
    const outs = (j.result?.outputs || []).map((o) => o.skipped
      ? `<li class="skip">${ts(o.stem)}: ${t("empty", "empty, not written")}</li>`
      : `<li class="${shell && shell.reveal ? "link" : ""}" data-path="${escapeHtml(o.path)}" title="${escapeHtml(o.path)}"><span class="on">${ts(o.stem)} → ${escapeHtml(o.path.split(/[\\/]/).pop())}</span>${VIDEO_EXT.test(o.path) ? "" : `<button class="ghost ed-open" data-edit="${escapeHtml(o.path)}" title="${escapeHtml(t("ed_open", "Edit"))}">${icon("scissors")}</button>`}</li>`).join("");
    const notes = (j.result?.notes || []).map((n) => `<div class="note">${escapeHtml(tNote(n))}</div>`).join("");
    const active = j.state === "queued" || j.state === "running";
    li.innerHTML = `
      <div class="jt"><b title="${escapeHtml(j.source)}">${escapeHtml(j.name)}</b>
        <span class="acts">
          ${j.state === "queued" ? `<button data-a="up">↑</button><button data-a="down">↓</button>` : ""}
          ${active ? `<button data-a="cancel" aria-label="Cancel">${icon("x")}</button>` : `<button data-a="remove" class="ghost" aria-label="Remove">${icon("trash")}</button>`}
        </span></div>
      <div class="bar"><i style="width:${(j.progress * 100).toFixed(1)}%"></i></div>
      <div class="st"><span>${j.paused ? t("paused_job", "Paused") : t(j.state, j.state)}${j.state === "running" && !j.paused ? " · " + escapeHtml(tMsg(j.message || "")) : ""}${j.device && active ? ` <span class="dev">${j.device === "cpu" ? "CPU" : "GPU"}</span>` : ""}</span><span>${Math.round(j.progress * 100)}%${j.paused ? "" : eta}</span></div>
      ${outs ? `<ul class="out">${outs}</ul>` : ""}${notes}
      ${j.error ? `<div class="err">${escapeHtml(j.error_code ? `${t("err_" + j.error_code, j.error)} · ${j.name}` : j.error)}</div>` : ""}`;
    li.querySelectorAll("button[data-a]").forEach((b) => (b.onclick = () => jobAction(j.id, b.dataset.a)));
    if (shell && shell.reveal) li.querySelectorAll("li[data-path]").forEach((x) => (x.onclick = () => shell.reveal(x.dataset.path)));
    li.querySelectorAll("button[data-edit]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); window.NyxEditor.open(b.dataset.edit); }));
    li.addEventListener("dragstart", () => li.classList.add("dragging"));
    li.addEventListener("dragend", async () => {
      li.classList.remove("dragging");
      await api("/api/jobs/reorder", { method: "POST", body: { order: $$("#jobs .job").map((x) => x.dataset.id) } });
    });
    ul.appendChild(li);
  }
  $("#jobCount").textContent = jobs.length;
  $("#jobCount").hidden = !jobs.length;
  $("#jobsEmpty").hidden = jobs.length > 0;
}

function bindQueue() {
  const ul = $("#jobs");
  ul.addEventListener("dragover", (e) => {
    e.preventDefault();
    const dragging = $(".job.dragging");
    if (!dragging) return;
    const after = [...ul.querySelectorAll(".job:not(.dragging)")].find((el) => e.clientY < el.getBoundingClientRect().top + el.offsetHeight / 2);
    after ? ul.insertBefore(dragging, after) : ul.appendChild(dragging);
  });
  $("#btnPause").onclick = () => api(paused ? "/api/queue/resume" : "/api/queue/pause", { method: "POST" });
  $("#btnClear").onclick = () => api("/api/jobs/clear", { method: "POST" });
}

async function jobAction(id, a) {
  if (a === "cancel") await api(`/api/jobs/${id}/cancel`, { method: "POST" });
  if (a === "remove") await api(`/api/jobs/${id}`, { method: "DELETE" });
  if (a === "up" || a === "down") await api(`/api/jobs/${id}/move`, { method: "POST", body: { delta: a === "up" ? -1 : 1 } });
  if (a === "remove") { jobs = jobs.filter((j) => j.id !== id); renderJobs(); }
}

function connectEvents() {
  const onEvent = (ev) => {
    paused = ev.paused;
    $("#btnPause").textContent = paused ? t("resume", "Resume") : t("pause", "Pause");
    if (ev.type === "list") jobs = ev.jobs;
    else if (ev.job) {
      const i = jobs.findIndex((j) => j.id === ev.job.id);
      if (ev.type === "removed") { if (i >= 0) jobs.splice(i, 1); }
      else if (i >= 0) jobs[i] = ev.job; else jobs.push(ev.job);
    }
    if (!$(".job.dragging")) renderJobs();
  };
  if (window.NyxLocal) return window.NyxLocal.subscribe(onEvent);
  const ws = new WebSocket(`ws://${location.host}/api/events?token=${encodeURIComponent(TOKEN)}`);
  ws.onmessage = (m) => onEvent(JSON.parse(m.data));
  ws.onclose = () => setTimeout(connectEvents, 1500);
}

// ---------------------------------------------------------------- A/B preview
let ab = { players: {}, active: "original", playing: false };
function stopAb() { Object.values(ab.players).forEach((a) => { a.pause(); a.src = ""; }); ab = { players: {}, active: "original", playing: false }; }

async function renderPreview() {
  if (!selected) return toast(t("select_file", "Select a file to preview"));
  const start = parseFloat($("#abStart").value) || 0;
  const end = parseFloat($("#abEnd").value) || start + 20;
  $("#abInfo").textContent = t("rendering", "Rendering preview…");
  $("#btnPreview").disabled = true;
  try {
    const r = await api("/api/preview", { method: "POST", body: { source: selected, start, end, settings, preset: "custom" } });
    stopAb();
    for (const [stem, url] of Object.entries(r.urls)) {
      const a = new Audio(media(url));
      a.preload = "auto";
      a.muted = stem !== "original";
      ab.players[stem] = a;
    }
    const lead = ab.players.original;
    lead.ontimeupdate = () => {
      $("#abSeek").value = lead.duration ? (lead.currentTime / lead.duration) * 1000 : 0;
    showVal($("#abSeek"));
      $("#abTime").textContent = `${fmtTime(r.start + lead.currentTime)} / ${fmtTime(r.end)}`;
      for (const a of Object.values(ab.players)) if (a !== lead && Math.abs(a.currentTime - lead.currentTime) > 0.04) a.currentTime = lead.currentTime;
    };
    lead.onended = () => { ab.playing = false; $("#abPlay").textContent = "▶"; };
    const notes = r.notes.map(tNote).join(" ");
    const empties = Object.entries(r.checks).filter(([, c]) => c.empty).map(([s]) => ts(s));
    $("#abInfo").textContent = `${r.model} · ${fmtTime(r.start)}–${fmtTime(r.end)}${empties.length ? " · " + empties.join(", ") + ": " + t("empty", "empty") : ""} ${notes}`;
    renderAbButtons();
  } catch (e) { $("#abInfo").textContent = e.message; }
  $("#btnPreview").disabled = false;
}

function renderAbButtons() {
  const box = $("#abButtons");
  if (!box) return;
  box.innerHTML = "";
  Object.keys(ab.players).forEach((stem, i) => {
    const b = document.createElement("button");
    b.innerHTML = `${ts(stem)}<kbd>${i + 1}</kbd>`;
    b.classList.toggle("on", stem === ab.active);
    b.onclick = () => switchAb(stem);
    box.appendChild(b);
  });
}

function switchAb(stem) {
  if (!ab.players[stem]) return;
  ab.active = stem;
  for (const [s, a] of Object.entries(ab.players)) a.muted = s !== stem; // all play in sync: switching is instant
  renderAbButtons();
}

function toggleAb() {
  const players = Object.values(ab.players);
  if (!players.length) return;
  ab.playing = !ab.playing;
  const t0 = ab.players.original.currentTime;
  players.forEach((a) => { a.currentTime = t0; ab.playing ? a.play() : a.pause(); });
  $("#abPlay").textContent = ab.playing ? "❚❚" : "▶";
}

function bindAb() {
  $("#btnPreview").onclick = renderPreview;
  $("#abPlay").onclick = toggleAb;
  $("#abSeek").oninput = (e) => {
    showVal(e.target);
    const lead = ab.players.original;
    if (!lead?.duration) return;
    const tm = (e.target.value / 1000) * lead.duration;
    Object.values(ab.players).forEach((a) => (a.currentTime = tm));
  };
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space" && Object.keys(ab.players).length) { e.preventDefault(); toggleAb(); }
    const n = parseInt(e.key, 10);
    if (n >= 1) switchAb(Object.keys(ab.players)[n - 1]);
  });
}

// ---------------------------------------------------------------- logs
function bindLogs() {
  const dlg = $("#logDlg");
  $("#btnLogs").onclick = async () => { $("#logText").textContent = await api("/api/logs"); $("#logMsg").textContent = ""; dlg.showModal(); };
  $("#logClose").onclick = () => dlg.close();
  $("#logCopy").onclick = async () => {
    const text = await api("/api/logs");
    try { await navigator.clipboard.writeText(text); } catch {
      const r = document.createRange(); r.selectNodeContents($("#logText")); getSelection().removeAllRanges(); getSelection().addRange(r); document.execCommand("copy");
    }
    $("#logMsg").textContent = t("copied", "Copied to clipboard");
  };
  $("#logSave").onclick = async () => { const r = await api("/api/logs/export", { method: "POST" }); $("#logMsg").textContent = `${t("saved_to", "Saved to")} ${r.path}`; };
}

// ---------------------------------------------------------------- quality pack
async function refreshModels() {
  const fresh = await api("/api/info");
  info = { ...info, ...fresh, hardware: info.hardware && info.hardware.compute ? info.hardware : fresh.hardware || info.hardware };
  const neural = info.models.filter((m) => m.backend !== "builtin" && m.available).length;
  const qp = $("#qp");
  qp.textContent = neural ? `${neural} ${t("models", "AI models")}` : t("qp_missing", "Quality Pack not installed");
  qp.classList.toggle("warn", !neural);
  qp.classList.toggle("gpu", !!neural);
  qp.title = info.models.map((m) => `${m.available ? "✓" : "·"} ${m.id} — ${m.description}`).join("\n");
}

let qpTimer = null;
async function pollQp() {
  const s = await api("/api/qualitypack");
  const running = s.state === "running";
  $("#qpBar").style.width = `${s.installed ? 100 : s.percent}%`;
  $("#qpTarget").textContent = `${t("qp_for", "Build:")} ${s.target.toUpperCase()} · ${s.location}` + (s.scope === "demucs" ? `  —  ${t("qp_demucs_only")}` : "");
  $("#qpStep").textContent = s.installed && !running ? t("qp_done", "Quality Pack is installed")
    : s.error ? `⚠ ${s.error}` : running ? `${s.step} · ${s.detail} · ${Math.round(s.percent)}%` : "";
  $("#qpInstall").hidden = running || s.installed;
  $("#qpCancel").hidden = !running;
  clearTimeout(qpTimer);
  if (running) qpTimer = setTimeout(pollQp, 1000);
  else if (s.state === "done") refreshModels();
}

function bindQp() {
  $("#qp").onclick = () => { $("#qpDlg").showModal(); pollQp(); };
  $("#qpClose").onclick = () => $("#qpDlg").close();
  $("#qpInstall").onclick = async () => { await api("/api/qualitypack/install", { method: "POST" }); pollQp(); };
  $("#qpCancel").onclick = async () => { await api("/api/qualitypack/cancel", { method: "POST" }); pollQp(); };
}

// ---------------------------------------------------------------- desktop shell extras
function bindShell() {
  if (!shell) return;
  if (shell.pickFolder) {
    $("#pickDir").hidden = false;
    $("#pickDir").onclick = async () => {
      const dir = await shell.pickFolder($("#output_dir").value);
      if (dir) { $("#output_dir").value = dir; settings.output_dir = dir; }
    };
  }
  if (shell.onUpdate) {
    let asked = false; // the user pressed "Check for updates" and is waiting for an answer
    const show = (u) => {
      if (!u) return;
      const ready = u.state === "downloaded", manual = u.state === "manual", loading = u.state === "downloading";
      $("#update").hidden = !(ready || manual || loading);
      $("#updateBtn").hidden = loading;
      if (ready) $("#updateText").textContent = `${t("update_ready", "New version ready:")} v${u.version}`;
      if (manual) $("#updateText").textContent = `${t("update_available", "New version available:")} v${u.version}`;
      if (loading) $("#updateText").textContent = `${t("update_downloading", "Downloading update")} v${u.version} · ${u.percent || 0}%`;
      $("#updateBtn").textContent = u.action === "install" ? t("install_update", "Install") : manual ? t("download", "Download") : t("restart", "Restart now");
      if (u.state === "error" && u.error === "install") toast(t("update_install_failed", "The update could not be installed"), 4000);
      if (!asked || u.state === "checking") return;
      asked = false;
      if (u.state === "none") toast(`${t("up_to_date", "Nyxora is up to date")} (v${u.current})`, 3500);
      else if (u.state === "error" && u.error !== "install") toast(t("update_check_failed", "Could not check for updates. Check your internet connection."), 4500);
    };
    shell.onUpdate(show);
    shell.updateStatus().then(show);
    $("#updateBtn").onclick = () => shell.installUpdate();
    if (shell.checkUpdate) {
      $("#btnUpdate").hidden = false;
      $("#btnUpdate").onclick = async () => {
        asked = true;
        toast(t("checking_updates", "Checking for updates…"), 8000);
        await shell.checkUpdate();
      };
    }
  }
}

// ---------------------------------------------------------------- boot
async function boot() {
  info = await api("/api/info");
  settings = clone(info.defaults);
  restoreSettings();
  const showHw = (h) => {
    if (!h) return;
    info.hardware = h;
    const hw = h.best, hwEl = $("#hw");
    hwEl.textContent = hw.kind === "cpu" ? `CPU · ${h.cpu_threads} ${t("threads", "threads")}` : `${hw.kind.toUpperCase()} · ${hw.name}`;
    hwEl.classList.toggle("gpu", hw.kind !== "cpu");
  };
  // GPU detection can take a few seconds on a cold start: show the app first, the GPU label when it is known.
  if (info.hardware) showHw(info.hardware);
  api("/api/hardware").then((h) => { showHw(h); showDevice(h); }).catch(() => {});
  refreshModels();
  $("#lang").innerHTML = LANGS.map((l) => `<option value="${l.code}">${l.name}</option>`).join("");
  $("#lang").value = currentLang();
  $("#lang").onchange = (e) => { localStorage.setItem("nyx-lang", e.target.value); applyLang(); };
  bindControls(); bindDrop(); bindQueue(); bindAb(); bindLogs(); bindQp(); bindShell(); bindGroups();
  renderPresets(); syncControls(); applyLang(); renderFiles(); connectEvents();
  showVal($("#abSeek"));
}
boot().catch((e) => { document.body.insertAdjacentHTML("afterbegin", `<p style="color:#ff5c7a;padding:20px">${t("unreachable", "Engine not reachable")}: ${escapeHtml(e.message)}</p>`); });
