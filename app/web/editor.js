// Audio editor: waveform, selection, cut / keep, volume, fades, normalize, join and reorder, undo / redo.
// The project is a list of clips (pieces of source files); every change is rendered by the engine
// (/api/edit/preview) and the waveform shows that result, so what you hear is exactly what Save writes.
// Uses app.js globals: $, $$, api, t, ts, media, toast, icon, fmtTime, escapeHtml, files, jobs, settings, shell.
(() => {
  const ed = { project: null, undo: [], redo: [], sel: null, pos: 0, prev: null, seq: 0, busy: false, names: {} };
  const player = new Audio();
  player.preload = "auto";
  let dlg, canvas, raf = 0, drag = null, renderTimer = 0;

  // ------------------------------------------------------------ timeline math (seconds)
  const len = (c) => c.end - c.start;
  const total = (p = ed.project) => p.clips.reduce((s, c) => s + len(c), 0);
  const clone = (o) => JSON.parse(JSON.stringify(o));
  // m:ss.t, truncated (not rounded) so the clock never runs ahead of the audio
  const clock = (s) => { s = Math.max(0, s); return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}.${Math.floor((s % 1) * 10)}`; };
  // Split the clips so that time t falls on a clip boundary.
  function splitAt(clips, t) {
    const out = [];
    let at = 0;
    for (const c of clips) {
      const l = len(c);
      if (t > at + 1e-6 && t < at + l - 1e-6) {
        const cut = c.start + (t - at);
        out.push({ ...c, end: cut }, { ...c, start: cut });
      } else out.push(c);
      at += l;
    }
    return out;
  }
  // Indexes of clips that lie inside [a, b] after splitting there.
  function inside(clips, a, b) {
    const idx = [];
    let at = 0;
    clips.forEach((c, i) => { const m = at + len(c) / 2; if (m > a && m < b) idx.push(i); at += len(c); });
    return idx;
  }
  // Neighbouring pieces of the same file that continue each other become one clip again.
  function merge(clips) {
    const out = [];
    for (const c of clips) {
      const p = out[out.length - 1];
      if (p && p.source === c.source && Math.abs(p.end - c.start) < 1e-6 && Math.abs(p.gain_db - c.gain_db) < 1e-6) p.end = c.end;
      else if (len(c) > 1e-4) out.push({ ...c });
    }
    return out;
  }
  function cutRange(a, b) {
    let cl = splitAt(splitAt(ed.project.clips, a), b);
    const del = new Set(inside(cl, a, b));
    return merge(cl.filter((_, i) => !del.has(i)));
  }
  function keepRange(a, b) {
    let cl = splitAt(splitAt(ed.project.clips, a), b);
    const keep = new Set(inside(cl, a, b));
    return merge(cl.filter((_, i) => keep.has(i)));
  }
  function gainRange(a, b, db) {
    let cl = splitAt(splitAt(ed.project.clips, a), b);
    const sel = new Set(inside(cl, a, b));
    return merge(cl.map((c, i) => (sel.has(i) ? { ...c, gain_db: Math.max(-60, Math.min(24, c.gain_db + db)) } : c)));
  }

  // ------------------------------------------------------------ history
  function commit(next, keepSel = false) {
    ed.undo.push(clone(ed.project));
    if (ed.undo.length > 100) ed.undo.shift();
    ed.redo = [];
    ed.project = next;
    if (!keepSel) ed.sel = null;
    ed.pos = Math.min(ed.pos, total());
    refresh();
  }
  function undo() { if (!ed.undo.length) return; ed.redo.push(clone(ed.project)); ed.project = ed.undo.pop(); ed.sel = null; refresh(); }
  function redo() { if (!ed.redo.length) return; ed.undo.push(clone(ed.project)); ed.project = ed.redo.pop(); ed.sel = null; refresh(); }

  // ------------------------------------------------------------ preview (rendered by the engine)
  function refresh() {
    syncTools();
    renderClips();
    draw();
    clearTimeout(renderTimer);
    renderTimer = setTimeout(renderPreview, 180);
  }
  async function renderPreview() {
    if (!ed.project.clips.length) { ed.prev = null; player.removeAttribute("src"); draw(); return; }
    const seq = ++ed.seq;
    setBusy(true);
    try {
      const r = await api("/api/edit/preview", { method: "POST", body: { project: ed.project } });
      if (seq !== ed.seq) return;
      const wasPlaying = !player.paused;
      ed.prev = r;
      player.src = media(r.url);
      player.currentTime = Math.min(ed.pos, r.duration);
      if (wasPlaying) player.play().catch(() => {});
    } catch (e) {
      if (seq === ed.seq) toast(tErr(e.message), 5000);
    } finally {
      if (seq === ed.seq) { setBusy(false); draw(); }
    }
  }
  const setBusy = (b) => { ed.busy = b; $("#edBusy").hidden = !b; };

  // ------------------------------------------------------------ drawing
  function draw() {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const T = ed.prev ? ed.prev.duration : total();
    const x = (s) => (T > 0 ? (s / T) * w : 0);
    // selection
    if (ed.sel) {
      g.fillStyle = "rgba(76,195,255,.16)";
      g.fillRect(x(ed.sel[0]), 0, Math.max(1, x(ed.sel[1]) - x(ed.sel[0])), h);
    }
    // waveform
    const mid = h / 2;
    if (ed.prev && ed.prev.peaks.length) {
      const [lo, hi] = ed.prev.peaks, n = lo.length;
      const grad = g.createLinearGradient(0, 0, w, 0);
      grad.addColorStop(0, "#4cc3ff"); grad.addColorStop(1, "#7b5cff");
      g.fillStyle = grad;
      for (let px = 0; px < w; px++) {
        const i0 = Math.floor((px / w) * n), i1 = Math.max(i0 + 1, Math.floor(((px + 1) / w) * n));
        let a = 0, b = 0;
        for (let i = i0; i < i1 && i < n; i++) { a = Math.min(a, lo[i]); b = Math.max(b, hi[i]); }
        const top = mid - b * (mid - 4), bot = mid - a * (mid - 4);
        g.fillRect(px, top, 1, Math.max(1, bot - top));
      }
    } else {
      g.fillStyle = "rgba(255,255,255,.08)"; g.fillRect(0, mid, w, 1);
    }
    // clip boundaries
    g.fillStyle = "rgba(255,182,72,.7)";
    let at = 0;
    for (const c of ed.project.clips.slice(0, -1)) { at += len(c); g.fillRect(Math.round(x(at)), 0, 1, h); }
    // selection edges and playhead
    if (ed.sel) { g.fillStyle = "#4cc3ff"; g.fillRect(x(ed.sel[0]), 0, 1, h); g.fillRect(x(ed.sel[1]) - 1, 0, 1, h); }
    g.fillStyle = "#fff"; g.fillRect(Math.round(x(ed.pos)), 0, 2, h);
    // fades
    g.strokeStyle = "rgba(255,255,255,.35)"; g.setLineDash([4, 4]); g.beginPath();
    if (ed.project.fade_in > 0) { g.moveTo(0, h); g.lineTo(x(ed.project.fade_in), 0); }
    if (ed.project.fade_out > 0) { g.moveTo(x(T - ed.project.fade_out), 0); g.lineTo(w, h); }
    g.stroke(); g.setLineDash([]);
    // readouts
    const f = clock;
    $("#edPos").textContent = f(ed.pos);
    $("#edLen").textContent = `${t("ed_length", "Length")}: ${f(T)}`;
    $("#edSel").textContent = ed.sel ? `${t("ed_selection", "Selection")}: ${f(ed.sel[0])} – ${f(ed.sel[1])} (${f(ed.sel[1] - ed.sel[0])})` : t("ed_no_sel", "Drag on the waveform to select a part");
  }
  function tick() {
    if (!player.paused) { ed.pos = player.currentTime; if (ed.stopAt && ed.pos >= ed.stopAt) { player.pause(); ed.stopAt = 0; } draw(); }
    raf = requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------ pointer: select / seek
  function timeAt(e) {
    const r = canvas.getBoundingClientRect(), T = ed.prev ? ed.prev.duration : total();
    return Math.max(0, Math.min(T, ((e.clientX - r.left) / r.width) * T));
  }
  function bindPointer() {
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); drag = { a: timeAt(e), x: e.clientX }; });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      if (Math.abs(e.clientX - drag.x) < 4) return;
      const b = timeAt(e);
      ed.sel = [Math.min(drag.a, b), Math.max(drag.a, b)];
      syncTools(); draw();
    });
    canvas.addEventListener("pointerup", (e) => {
      if (!drag) return;
      if (Math.abs(e.clientX - drag.x) < 4) { ed.sel = null; seek(timeAt(e)); }
      drag = null; syncTools(); draw();
    });
  }
  function seek(s) { ed.pos = s; ed.stopAt = 0; if (ed.prev) player.currentTime = Math.min(s, ed.prev.duration); draw(); }

  // ------------------------------------------------------------ tools
  function syncTools() {
    const hasSel = !!ed.sel && ed.sel[1] - ed.sel[0] > 0.01, empty = !ed.project.clips.length;
    $("#edCut").disabled = !hasSel; $("#edKeep").disabled = !hasSel; $("#edPlaySel").disabled = !hasSel;
    $("#edUndo").disabled = !ed.undo.length; $("#edRedo").disabled = !ed.redo.length;
    $("#edSave").disabled = empty; $("#edPlay").disabled = empty;
    $("#edGainApply").textContent = hasSel ? t("ed_apply_sel", "Apply to selection") : t("ed_apply_all", "Apply to whole file");
    $("#edFadeIn").value = ed.project.fade_in; $("#edFadeOut").value = ed.project.fade_out;
    $("#edNorm").checked = !!ed.project.normalize;
    $("#edNorm").closest("label").classList.toggle("on", !!ed.project.normalize);
  }
  function renderClips() {
    const ul = $("#edClips");
    ul.innerHTML = "";
    ed.project.clips.forEach((c, i) => {
      const li = document.createElement("li");
      const g = c.gain_db ? ` · ${c.gain_db > 0 ? "+" : ""}${c.gain_db.toFixed(1)} dB` : "";
      li.innerHTML = `<span class="ed-ci">${i + 1}</span><span class="ed-cn"><b></b><small>${clock(c.start)}–${clock(c.end)} · ${clock(len(c))}${g}</small></span>
        <button class="ghost" data-a="up" aria-label="Up" ${i === 0 ? "disabled" : ""}>↑</button><button class="ghost" data-a="down" aria-label="Down" ${i === ed.project.clips.length - 1 ? "disabled" : ""}>↓</button><button class="ghost" data-a="del" aria-label="Remove">${icon("x")}</button>`;
      li.querySelector("b").textContent = ed.names[c.source] || c.source.split(/[\\/]/).pop();
      li.querySelectorAll("button").forEach((b) => (b.onclick = () => {
        const cl = clone(ed.project.clips);
        if (b.dataset.a === "del") cl.splice(i, 1);
        else { const j = b.dataset.a === "up" ? i - 1 : i + 1; [cl[i], cl[j]] = [cl[j], cl[i]]; }
        commit({ ...ed.project, clips: merge(cl) });
      }));
      ul.appendChild(li);
    });
    $("#edClipsH").hidden = ed.project.clips.length < 2;
  }
  // Everything that can be opened: the added files and the outputs of finished jobs.
  function sourceList() {
    const out = files.map((f) => ({ path: f.path, name: f.name, duration: f.duration, kind: "file" }));
    for (const j of jobs) for (const o of j.result?.outputs || []) if (o.path) out.push({ path: o.path, name: o.path.split(/[\\/]/).pop(), kind: "out" });
    return out;
  }
  async function durationOf(src) {
    if (src.duration) return src.duration;
    const meta = await api("/api/probe", { method: "POST", body: { source: src.path } });
    return meta.duration;
  }
  function fillSources() {
    const list = sourceList(), sel = $("#edAddSrc");
    const group = (kind, label) => {
      const items = list.filter((s) => s.kind === kind);
      return items.length ? `<optgroup label="${escapeHtml(label)}">${items.map((s) => `<option value="${escapeHtml(s.path)}">${escapeHtml(s.name)}</option>`).join("")}</optgroup>` : "";
    };
    sel.innerHTML = group("file", t("files", "Files")) + group("out", t("outputs", "Outputs"));
    $("#edAdd").disabled = !list.length;
    for (const s of list) ed.names[s.path] = s.name;
  }

  function bind() {
    dlg = $("#edDlg"); canvas = $("#edWave");
    bindPointer();
    $("#edClose").onclick = () => dlg.close();
    dlg.addEventListener("close", () => { player.pause(); cancelAnimationFrame(raf); });
    $("#edPlay").onclick = () => { if (player.paused) { ed.stopAt = 0; player.currentTime = ed.pos; player.play().catch(() => {}); } else player.pause(); };
    player.onplay = player.onpause = () => { $("#edPlay").innerHTML = icon(player.paused ? "play" : "pause"); };
    player.onended = () => { ed.pos = 0; draw(); };
    $("#edPlaySel").onclick = () => { if (!ed.sel) return; player.currentTime = ed.sel[0]; ed.pos = ed.sel[0]; ed.stopAt = ed.sel[1]; player.play().catch(() => {}); };
    $("#edCut").onclick = () => { if (ed.sel) { const a = ed.sel[0]; commit({ ...ed.project, clips: cutRange(...ed.sel) }); ed.pos = a; } };
    $("#edKeep").onclick = () => { if (ed.sel) { commit({ ...ed.project, clips: keepRange(...ed.sel) }); ed.pos = 0; } };
    $("#edUndo").onclick = undo; $("#edRedo").onclick = redo;
    const gain = $("#edGain");
    gain.oninput = () => { gain.parentElement.querySelector("output").textContent = `${gain.value > 0 ? "+" : ""}${gain.value} dB`; gain.style.setProperty("--p", `${((gain.value - gain.min) / (gain.max - gain.min)) * 100}%`); };
    $("#edGainApply").onclick = () => {
      const db = parseFloat(gain.value);
      if (!db) return;
      const [a, b] = ed.sel || [0, total()];
      commit({ ...ed.project, clips: gainRange(a, b, db) }, true);
      gain.value = 0; gain.oninput();
    };
    const fade = (id, key) => ($(id).onchange = (e) => {
      const v = Math.max(0, Math.min(parseFloat(e.target.value) || 0, total() / 2));
      if (v !== ed.project[key]) commit({ ...ed.project, [key]: Math.round(v * 10) / 10 }, true);
    });
    fade("#edFadeIn", "fade_in"); fade("#edFadeOut", "fade_out");
    $("#edNorm").onchange = (e) => commit({ ...ed.project, normalize: e.target.checked }, true);
    $("#edAdd").onclick = async () => {
      const src = sourceList().find((s) => s.path === $("#edAddSrc").value);
      if (!src) return;
      try {
        const d = await durationOf(src);
        commit({ ...ed.project, clips: [...ed.project.clips, { source: src.path, start: 0, end: d, gain_db: 0 }] }, true);
      } catch (e) { toast(`${src.name}: ${tErr(e.message)}`, 5000); }
    };
    $("#edSave").onclick = async () => {
      $("#edSave").disabled = true;
      try {
        const r = await api("/api/edit/save", { method: "POST", body: { project: ed.project, settings: { ...settings, preset: "custom" }, preset: "custom" } });
        const name = r.path.split(/[\\/]/).pop();
        toast(`${t("ed_saved", "Saved")}: ${name}`, 4000);
        const last = $("#edLast");
        last.textContent = `${t("ed_saved", "Saved")}: ${name}`;
        last.title = r.path; last.hidden = false;
        last.classList.toggle("link", !!(shell && shell.reveal));
        last.onclick = () => shell && shell.reveal && shell.reveal(r.path);
      } catch (e) { toast(tErr(e.message), 5000); }
      finally { $("#edSave").disabled = !ed.project.clips.length; }
    };
    // Keyboard: Space play/pause, Delete cut, Ctrl+Z / Ctrl+Y undo/redo, Escape clear selection.
    dlg.addEventListener("keydown", (e) => {
      if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) && e.target.type !== "range") return;
      if (e.code === "Space") { e.preventDefault(); $("#edPlay").click(); }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); $("#edCut").click(); }
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); }
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); }
      else if (e.key === "Escape" && ed.sel) { e.preventDefault(); ed.sel = null; syncTools(); draw(); }
    });
    window.addEventListener("resize", () => dlg.open && draw());
  }

  // ------------------------------------------------------------ open
  async function open(path, name, duration) {
    if (!dlg) bind();
    try {
      const d = duration || (await api("/api/probe", { method: "POST", body: { source: path } })).duration;
      ed.names[path] = name || path.split(/[\\/]/).pop();
      ed.project = { clips: [{ source: path, start: 0, end: d, gain_db: 0 }], fade_in: 0, fade_out: 0, normalize: false };
    } catch (e) { toast(`${name || ""}: ${tErr(e.message)}`, 5000); return; }
    ed.undo = []; ed.redo = []; ed.sel = null; ed.pos = 0; ed.prev = null;
    $("#edName").textContent = ed.names[path];
    $("#edLast").hidden = true;
    $("#edGain").value = 0; $("#edGain").oninput();
    fillSources();
    dlg.showModal();
    cancelAnimationFrame(raf); raf = requestAnimationFrame(tick);
    refresh();
  }
  window.NyxEditor = { open, _state: ed };
})();
