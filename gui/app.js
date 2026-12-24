/* =========================================================
   Arabic → English NMT GUI · frontend
   - Live (debounced) translation while typing
   - Talks to gui/server.py (/api/status, /api/translate)
   - Falls back to an explicitly labelled offline demo phrasebook
     when a model checkpoint is not available
   ========================================================= */

const MODELS = {
  T0: {
    name: "Transformer",
    color: "#4F46E5", bg: "#EEF2FF",
    desc: "The classic baseline: Self-Attention + Cross-Attention + FFN",
    tags: ["d=256", "3+3 layers", "Attention O(L²)"],
    report: "../docs/02-T0-TRANSFORMER.md",
    arch: {
      "Encoder": "Self-Attention + FFN (ReLU)",
      "Decoder": "Causal Self-Attn + Cross-Attn + FFN",
      "Order": "PositionalEncoding (sin/cos)",
      "Inference": "Beam 4 · no cache",
      "Training": "AdamW 5e-4 constant · dropout 0.1",
    },
  },
  M1: {
    name: "BiMamba1 (S6)",
    color: "#0D9488", bg: "#CCFBF1",
    desc: "Bidirectional Selective SSM + hybrid decoder with cross-attention",
    tags: ["d=512", "d_state=16", "step() O(1)"],
    report: "../docs/03-M1-BIMAMBA1.md",
    arch: {
      "Encoder": "Forward S6 + Backward S6 (padding-safe reversal)",
      "Decoder": "Causal S6 + Cross-Attention",
      "Order": "Recurrence carries order",
      "Inference": "Batched Beam 4 + state reordering",
      "Training": "Warmup 400 + Cosine · dropout 0.3",
    },
  },
  M2: {
    name: "BiMamba2 (SSD)",
    color: "#D97706", bg: "#FEF3C7",
    desc: "Same design as M1 with a faster State-Space Duality block",
    tags: ["d=512", "d_state=64", "chunk=16"],
    report: "../docs/04-M2-BIMAMBA2.md",
    arch: {
      "Encoder": "Forward SSD + Backward SSD",
      "Decoder": "Causal SSD + Cross-Attention",
      "Order": "Recurrence carries order",
      "Inference": "Batched Beam 4 + cached step()",
      "Training": "SSD via einsums · 16 SSM heads",
    },
  },
  M3: {
    name: "BiMamba3",
    color: "#7C3AED", bg: "#EDE9FE",
    desc: "External Mamba3 + PositionalEncoding + GELU FFN in every block",
    tags: ["d=128", "PE + FFN", "1 seed"],
    report: "../docs/05-M3-BIMAMBA3.md",
    arch: {
      "Encoder": "Fwd + Bwd Mamba3 + FFN (GELU)",
      "Decoder": "Mamba3 + Cross-Attn + FFN (GELU)",
      "Order": "PositionalEncoding (like T0)",
      "Inference": "Simple Beam 4 · no cache",
      "Training": "Warmup 20 + Cosine · batch=16",
    },
  },
};

const EXAMPLES = [
  "مرحبا كيف حالك؟",
  "أنا أحب القراءة.",
  "أين المكتبة؟",
  "شكرا جزيلا",
  "صباح الخير",
  "كيف حالك؟",
  "ماذا تريد بعد ذلك؟",
  "اللغة العربية جميلة",
];

/* Offline demo phrasebook - ONLY for previewing the UI when no checkpoint
   exists. Every demo result is clearly labelled as such. */
const PHRASES = [
  ["مرحبا كيف حالك؟", "Hello, how are you?"],
  ["كيف حالك؟", "How are you?"],
  ["أنا أحب القراءة.", "I love reading."],
  ["أنا أحب القراءة", "I love reading"],
  ["أين المكتبة؟", "Where is the library?"],
  ["أين المكتبة", "Where is the library"],
  ["ماذا تريد بعد ذلك؟", "What do you want next?"],
  ["شكرا جزيلا", "Thank you very much"],
  ["شكرا", "Thank you"],
  ["صباح الخير", "Good morning"],
  ["مساء الخير", "Good evening"],
  ["تصبح على خير", "Good night"],
  ["أهلا وسهلا", "Welcome"],
  ["مع السلامة", "Goodbye"],
  ["الى اللقاء", "See you later"],
  ["نعم", "Yes"],
  ["لا", "No"],
  ["من فضلك", "Please"],
  ["عفوا", "Excuse me / You're welcome"],
  ["آسف", "Sorry"],
  ["حسنا", "Okay"],
  ["جيد جدا", "Very good"],
  ["ممتاز", "Excellent"],
  ["جميل", "Beautiful"],
  ["جميلة", "Beautiful (f.)"],
  ["كبير", "Big"],
  ["صغير", "Small"],
  ["جديد", "New"],
  ["قديم", "Old"],
  ["سريع", "Fast"],
  ["بطيء", "Slow"],
  ["اليوم", "Today"],
  ["غدا", "Tomorrow"],
  ["أمس", "Yesterday"],
  ["الآن", "Now"],
  ["دائما", "Always"],
  ["أبدا", "Never"],
  ["ربما", "Maybe"],
  ["بالطبع", "Of course"],
  ["ممكن", "Possible / Can"],
  ["المكتبة", "The library"],
  ["الجامعة", "The university"],
  ["المدرسة", "The school"],
  ["البيت", "The house / home"],
  ["المدينة", "The city"],
  ["القاهرة", "Cairo"],
  ["اللغة العربية جميلة", "The Arabic language is beautiful"],
  ["اللغة العربية", "The Arabic language"],
  ["اللغة الانجليزية", "The English language"],
  ["اللغة", "The language"],
  ["العربية", "Arabic"],
  ["الانجليزية", "English"],
  ["الكتاب", "The book"],
  ["الكتب", "The books"],
  ["القراءة", "Reading"],
  ["الكتابة", "Writing"],
  ["الترجمة", "Translation"],
  ["الماء", "Water"],
  ["القهوة", "Coffee"],
  ["الشاي", "Tea"],
  ["الطعام", "Food"],
  ["الصديق", "The friend"],
  ["الصديقة", "The friend (f.)"],
  ["العائلة", "The family"],
  ["الأب", "The father"],
  ["الأم", "The mother"],
  ["الطالب", "The student"],
  ["الطالبة", "The student (f.)"],
  ["المعلم", "The teacher"],
  ["العمل", "Work / Job"],
  ["الوقت", "Time"],
  ["العالم", "The world"],
  ["الحياة", "Life"],
  ["السلام", "Peace"],
  ["أنا", "I"],
  ["أنت", "You"],
  ["هو", "He"],
  ["هي", "She"],
  ["نحن", "We"],
  ["هم", "They"],
  ["أحب", "I love / like"],
  ["أريد", "I want"],
  ["أذهب", "I go"],
  ["أعمل", "I work"],
  ["أدرس", "I study"],
  ["أين", "Where"],
  ["ماذا", "What"],
  ["من", "Who / From"],
  ["لماذا", "Why"],
  ["كيف", "How"],
  ["متى", "When"],
  ["و", "and"],
  ["في", "in"],
  ["إلى", "to"],
  ["على", "on"],
  ["مع", "with"],
  ["بدون", "without"],
  ["لكن", "but"],
  ["أو", "or"],
  ["هذا", "This"],
  ["ذلك", "That"],
  ["كل", "All / Every"],
  ["جدا", "Very"],
];

const SORTED_PHRASES = [...PHRASES].sort((a, b) => b[0].length - a[0].length);

function normalizeDemo(s) {
  return s.trim()
    .replace(/[إأآٱ]/g, "ا")
    .replace(/ى/g, "ي")
    .replace(/[\u064B-\u065F\u0670]/g, "")
    .replace(/[؟?]/g, "?")
    .replace(/[،,]/g, ",")
    .replace(/\s+/g, " ");
}

function demoTranslate(text) {
  const clean = normalizeDemo(text);
  if (!clean) return "";
  // 1) exact phrase match
  for (const [ar, en] of SORTED_PHRASES) {
    if (clean === normalizeDemo(ar)) return en;
  }
  // 2) greedy phrase substitution; unknown words stay bracketed
  let rest = clean;
  const parts = [];
  let matchedAny = false;
  while (rest.length) {
    let hit = null;
    for (const [ar, en] of SORTED_PHRASES) {
      const na = normalizeDemo(ar);
      if (rest.startsWith(na + " ") || rest === na || rest.startsWith(na + "?") || rest.startsWith(na + ",")) {
        hit = [na, en]; break;
      }
    }
    if (!hit) {
      const sp = rest.indexOf(" ");
      const tok = sp === -1 ? rest : rest.slice(0, sp);
      parts.push(`[${tok}]`);
      rest = sp === -1 ? "" : rest.slice(sp + 1);
    } else {
      parts.push(hit[1]);
      rest = rest.slice(hit[0].length).trim();
      matchedAny = true;
    }
  }
  if (!matchedAny) return "[…]";
  return parts.join(" ").replace(/\s+([?.!,])/g, "$1");
}

/* ---------------- State & DOM ---------------- */
const $ = (id) => document.getElementById(id);
const state = {
  selected: localStorage.getItem("nmt_model") || "T0",
  status: null,
  online: false,
  reqId: 0,
  timer: null,
};
if (!MODELS[state.selected]) state.selected = "T0";

function applyAccent(modelId) {
  const m = MODELS[modelId];
  document.documentElement.style.setProperty("--accent", m.color);
  document.documentElement.style.setProperty("--accent-bg", m.bg);
}

function renderModelCards() {
  const grid = $("modelGrid");
  grid.innerHTML = "";
  for (const [id, m] of Object.entries(MODELS)) {
    const st = state.status?.models?.[id] || { mode: "demo", reason: "Demo mode" };
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "model-card" + (id === state.selected ? " selected" : "");
    btn.setAttribute("role", "radio");
    btn.setAttribute("aria-checked", String(id === state.selected));
    btn.style.setProperty("--card-accent", m.color);
    btn.style.setProperty("--card-bg", m.bg);
    btn.title = st.reason || `${id} model`;
    btn.innerHTML = `
      <div class="mc-top">
        <div class="mc-code">${id}</div>
        <div>
          <div class="mc-name">${m.name}</div>
          <div class="mc-sub" dir="ltr">${id} · ${m.tags[0]}</div>
        </div>
      </div>
      <div class="mc-desc">${m.desc}</div>
      <div class="mc-tags">${m.tags.map(t => `<span class="mc-tag">${t}</span>`).join("")}</div>
      <div class="mc-status ${st.mode === "live" ? "live" : "demo"}">
        <span class="dot"></span>
        ${st.mode === "live" ? `Weights loaded: ${st.checkpoint}` : "Demo (no checkpoint)"}
      </div>`;
    btn.addEventListener("click", () => selectModel(id));
    grid.appendChild(btn);
  }
}

function renderInfo() {
  const m = MODELS[state.selected];
  const st = state.status?.models?.[state.selected] || {};
  $("infoCard").innerHTML = `
    <div>
      <h3><span style="color:${m.color}">${state.selected}</span> · ${m.name}</h3>
      <p>${m.desc}</p>
      <p>Current status: <strong>${st.mode === "live" ? "Real inference from loaded checkpoint" : "UI preview (Demo mode)"}</strong></p>
      ${st.reason ? `<p style="font-size:11.5px">${st.reason}</p>` : ""}
      <div class="info-links">
        <a href="${m.report}">📄 Full line-by-line report</a>
        <a href="../codes/${codeFile(state.selected)}">💻 Original script</a>
      </div>
    </div>
    <div class="info-arch">
      ${Object.entries(m.arch).map(([k, v]) =>
        `<div class="info-row"><span>${k}</span><span>${v}</span></div>`).join("")}
    </div>`;
}

function codeFile(id) {
  return {
    T0: "Machine_translation_gpu_full_run.py",
    M1: "M1_BiMamba1_NMT_with_eval_GPU_run.py",
    M2: "M2_BiMamba2_NMT_with_eval.py",
    M3: "M3_BiMamba3_NMT_with_eval.py",
  }[id];
}

function selectModel(id) {
  state.selected = id;
  localStorage.setItem("nmt_model", id);
  applyAccent(id);
  renderModelCards();
  renderInfo();
  runTranslation();
}

function updateStatusUI() {
  const dot = $("backendDot");
  const text = $("backendText");
  if (state.online) {
    dot.className = "status-dot online";
    const liveCount = Object.values(state.status.models || {}).filter(s => s.mode === "live").length;
    text.textContent = `Server connected · ${liveCount} of 4 models ready for real inference`;
  } else {
    dot.className = "status-dot offline";
    text.textContent = "No server (HTML opened directly) · demo preview only";
  }
  $("ckptDirText").textContent = state.status?.checkpoint_dir
    ? `Checkpoints: ${state.status.checkpoint_dir}` : "";
  renderModelCards();
  renderInfo();
}

/* ---------------- Translation ---------------- */
async function fetchStatus() {
  try {
    const r = await fetch("/api/status", { cache: "no-store" });
    if (!r.ok) throw new Error("status " + r.status);
    state.status = await r.json();
    state.online = true;
  } catch {
    state.online = false;
    state.status = null;
  }
  updateStatusUI();
}

async function requestLive(modelId, text) {
  const r = await fetch("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: modelId, text, beam: 4, max_len: 64 }),
  });
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

function setModeBadge(mode) {
  const b = $("modeBadge");
  b.className = "mode-badge " + mode;
  b.textContent = mode === "live" ? "Real inference" : "Demo preview";
  const n = $("demoNotice");
  n.className = "notice" + (mode === "live" ? " live" : "");
  n.innerHTML = mode === "live"
    ? `<strong>Real inference:</strong> running loaded checkpoint for <strong>${state.selected}</strong>.`
    : `<strong>Demo preview:</strong> no checkpoint is loaded yet, so this translation comes from a
       small built-in phrasebook for testing the UI only — it is <em>not</em> the output of a trained model.
       <a href="../docs/08-RUNNING.md">How do I load real weights?</a>`;
}

async function runTranslation() {
  const text = $("arInput").value.trim();
  $("charCount").textContent = `${$("arInput").value.length} chars`;
  const out = $("outputText");
  const metrics = $("metrics");
  if (!text) {
    out.innerHTML = '<span class="placeholder">Your translation will appear here as you type…</span>';
    metrics.innerHTML = "<span>Latency: —</span><span>Tokens: —</span><span>Beam: 4</span>";
    setModeBadge("demo");
    return;
  }
  const id = ++state.reqId;
  const modelId = state.selected;
  out.innerHTML = '<span class="loading">Translating…</span>';

  const t0 = performance.now();
  let result;
  if (state.online) {
    try { result = await requestLive(modelId, text); }
    catch { result = { mode: "demo", translation: null }; }
  } else {
    result = { mode: "demo", translation: null };
  }
  if (id !== state.reqId) return; // stale response

  const elapsed = (performance.now() - t0).toFixed(0);
  if (result.mode === "live" && result.translation) {
    out.textContent = result.translation;
    setModeBadge("live");
    metrics.innerHTML = `<span>Latency: ${result.latency_ms ?? elapsed} ms</span>
      <span>Tokens: ${result.src_tokens ?? "—"}</span>
      <span>Beam: ${result.beam ?? 4}</span>
      <span>Device: ${result.device ?? "—"}</span>`;
  } else {
    out.textContent = demoTranslate(text);
    setModeBadge("demo");
    metrics.innerHTML = `<span>Latency: ${elapsed} ms (local)</span>
      <span>Demo phrasebook</span><span>Beam: 4</span>`;
  }
}

function scheduleTranslation() {
  if (!$("liveToggle").checked) return;
  clearTimeout(state.timer);
  state.timer = setTimeout(runTranslation, Number($("debounceRange").value));
}

async function runCompare() {
  const text = $("arInput").value.trim();
  const grid = $("compareGrid");
  grid.classList.remove("hidden");
  if (!text) {
    grid.innerHTML = '<p style="color:var(--muted);font-size:13px">Type an Arabic sentence first to compare all four models.</p>';
    return;
  }
  grid.innerHTML = Object.keys(MODELS).map(id =>
    `<div class="cmp-card" style="--cmp:${MODELS[id].color}" id="cmp-${id}">
       <div class="cmp-head"><span class="cmp-tag">${id} · ${MODELS[id].name}</span>
       <span class="cmp-mode">…</span></div>
       <div class="cmp-out">…</div><div class="cmp-foot"></div></div>`).join("");

  await Promise.all(Object.keys(MODELS).map(async (id) => {
    const card = $(`cmp-${id}`);
    const t0 = performance.now();
    let result = { mode: "demo", translation: null };
    if (state.online) {
      try { result = await requestLive(id, text); } catch { /* demo fallback */ }
    }
    const ms = result.latency_ms ?? (performance.now() - t0).toFixed(0);
    card.querySelector(".cmp-mode").textContent = result.mode === "live" ? "real" : "demo";
    card.querySelector(".cmp-out").textContent = result.mode === "live"
      ? result.translation : demoTranslate(text);
    card.querySelector(".cmp-foot").textContent =
      result.mode === "live" ? `${result.checkpoint} · ${ms} ms` : "demo phrasebook (no checkpoint)";
  }));
}

/* ---------------- Boot ---------------- */
function init() {
  applyAccent(state.selected);
  $("examples").innerHTML = EXAMPLES.map(e =>
    `<button type="button" class="ex-chip">${e}</button>`).join("");
  $("examples").addEventListener("click", (ev) => {
    const chip = ev.target.closest(".ex-chip");
    if (!chip) return;
    $("arInput").value = chip.textContent;
    runTranslation();
  });
  $("arInput").addEventListener("input", scheduleTranslation);
  $("arInput").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      clearTimeout(state.timer);
      runTranslation();
    }
  });
  $("translateBtn").addEventListener("click", () => {
    clearTimeout(state.timer); runTranslation();
  });
  $("clearBtn").addEventListener("click", () => {
    $("arInput").value = ""; runTranslation(); $("arInput").focus();
  });
  $("copyBtn").addEventListener("click", async () => {
    const text = $("outputText").textContent;
    if (!text || $("outputText").querySelector(".placeholder")) return;
    try { await navigator.clipboard.writeText(text); $("copyBtn").textContent = "✅ Copied"; }
    catch { $("copyBtn").textContent = "❌ Copy failed"; }
    setTimeout(() => { $("copyBtn").textContent = "📋 Copy"; }, 1400);
  });
  $("debounceRange").addEventListener("input", () => {
    $("debounceVal").textContent = `${$("debounceRange").value}ms`;
  });
  $("compareBtn").addEventListener("click", runCompare);

  renderModelCards();
  renderInfo();
  runTranslation();
  fetchStatus().then(() => runTranslation());
}

document.addEventListener("DOMContentLoaded", init);
