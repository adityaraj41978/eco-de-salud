const API_BASE =
  window.ECO_API_BASE ||
  (window.location.protocol.startsWith("http") ? window.location.origin : "http://127.0.0.1:8000");
const ANALYZE_URL = `${API_BASE}/analyze`;
const ADVICE_URL = `${API_BASE}/advice`;
const BASELINE_URL = `${API_BASE}/baseline`;

const recordBtn = document.getElementById("recordBtn");
const audioUpload = document.getElementById("audioUpload");
const timerDisplay = document.getElementById("timerDisplay");
const loadingState = document.getElementById("loadingState");
const resultSection = document.getElementById("resultSection");
const statusBadge = document.getElementById("statusBadge");
const adviceText = document.getElementById("adviceText");
const adviceWrap = document.getElementById("adviceWrap");
const speakBtn = document.getElementById("speakBtn");
const languageSelect = document.getElementById("languageSelect");
const voiceProfileSelect = document.getElementById("voiceProfileSelect");
const setBaselineCheckbox = document.getElementById("setBaselineCheckbox");
const baselineBadge = document.getElementById("baselineBadge");
const themeToggle = document.getElementById("themeToggle");
const textSizeBtn = document.getElementById("textSizeBtn");
const resetDataBtn = document.getElementById("resetDataBtn");
const waveWrap = document.getElementById("waveWrap");
const waveCanvas = document.getElementById("waveCanvas");
const recordCard = document.querySelector(".record-card");

let mediaRecorder;
let audioChunks = [];
let countdownInterval;
let secondsLeft = 30;
let isRecording = false;

let liveAudioCtx = null;
let liveAnalyser = null;
let liveAnimId = null;

let currentTheme = "light";
let largeTextEnabled = false;
let currentUsername = "guest";

function getBackendLangCode() {
  const val = (languageSelect?.value || "English").toLowerCase();
  if (val.startsWith("hi") || val.includes("hindi")) return "hi";
  if (val.startsWith("ta") || val.includes("tamil")) return "ta";
  return "en";
}

function updateBaselineBadge(pitchHz, samples = 0, ready = false) {
  if (!baselineBadge) return;
  const count = Number(samples || 0);
  const userTag = currentUsername !== "guest" ? `${currentUsername} • ` : "";
  if (!ready) {
    baselineBadge.textContent = `${userTag}Calibrating Baseline: Day ${Math.min(count, 3)}/3`;
    return;
  }
  if (typeof pitchHz === "number" && Number.isFinite(pitchHz) && pitchHz > 0) {
    baselineBadge.textContent = `${userTag}Personal Baseline: ${pitchHz.toFixed(1)} Hz`;
  } else {
    baselineBadge.textContent = `${userTag}Personal Baseline: Active`;
  }
}

async function loadInitialBaseline() {
  try {
    const res = await fetch(`${BASELINE_URL}?username=${encodeURIComponent(currentUsername)}`);
    if (!res.ok) return;
    const data = await res.json();
    updateBaselineBadge(data.baseline_pitch_hz, data.baseline_samples, data.baseline_ready);
    if (Array.isArray(data.history) && data.history.length > 0 && window.renderTrendChart) {
      window.renderTrendChart(data.history);
    }
  } catch (err) {
    console.warn("Could not load initial baseline:", err);
  }
}

function syncSharedPrefsFromSignIn() {
  try {
    const raw = localStorage.getItem("eco_de_salud_prefs_v1");
    if (!raw) return;
    const prefs = JSON.parse(raw);
    if (typeof prefs.username === "string" && prefs.username.trim()) {
      currentUsername = prefs.username.trim();
    }
    if (prefs.theme === "dark" || prefs.theme === "light") currentTheme = prefs.theme;
    if (typeof prefs.largeText === "boolean") largeTextEnabled = prefs.largeText;
    if (languageSelect) {
      if (prefs.lang === "hi") languageSelect.value = "Hindi";
      if (prefs.lang === "ta") languageSelect.value = "Tamil";
      if (prefs.lang === "en") languageSelect.value = "English";
    }
    if (voiceProfileSelect && ["auto", "male", "female"].includes(prefs.voiceProfile)) {
      voiceProfileSelect.value = prefs.voiceProfile;
    }
  } catch (_) {}
}

function saveVoiceProfilePref() {
  try {
    const raw = localStorage.getItem("eco_de_salud_prefs_v1");
    const prefs = raw ? JSON.parse(raw) : {};
    prefs.voiceProfile = voiceProfileSelect?.value || "auto";
    localStorage.setItem("eco_de_salud_prefs_v1", JSON.stringify(prefs));
  } catch (_) {}
}

function applyThemeState() {
  const isDark = currentTheme === "dark";
  document.documentElement.setAttribute("data-theme", currentTheme);
  document.documentElement.classList.toggle("dark", isDark);
  if (themeToggle) {
    themeToggle.textContent = isDark ? "☀️ Light Mode" : "🌙 Dark Mode";
    themeToggle.setAttribute("aria-pressed", String(isDark));
    themeToggle.setAttribute(
      "aria-label",
      isDark ? "Switch to Light Mode" : "Switch to Dark Mode"
    );
  }
}

function applyTextSizeState() {
  document.documentElement.classList.toggle("text-large", largeTextEnabled);
  if (textSizeBtn) {
    textSizeBtn.setAttribute("aria-pressed", String(largeTextEnabled));
    textSizeBtn.classList.toggle("active-large", largeTextEnabled);
    textSizeBtn.innerHTML = largeTextEnabled
      ? "<strong>A</strong> Normal Text"
      : "<strong>A+</strong> Larger Text";
  }
}

syncSharedPrefsFromSignIn();
applyThemeState();
applyTextSizeState();
loadInitialBaseline();

voiceProfileSelect?.addEventListener("change", saveVoiceProfilePref);

themeToggle?.addEventListener("click", () => {
  currentTheme = currentTheme === "dark" ? "light" : "dark";
  applyThemeState();
});

textSizeBtn?.addEventListener("click", () => {
  largeTextEnabled = !largeTextEnabled;
  applyTextSizeState();
});

resetDataBtn?.addEventListener("click", async () => {
  const confirmed = confirm(
    `Reset all baseline and 30-day history data for "${currentUsername}"?`
  );
  if (!confirmed) return;

  try {
    const res = await fetch(
      `${API_BASE}/reset?username=${encodeURIComponent(currentUsername)}`,
      { method: "POST" }
    );
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    updateBaselineBadge(0, 0, false);
    resultSection?.classList.add("hidden");
    if (window.renderTrendChart) window.renderTrendChart([]);
    alert(`Data cleared for ${currentUsername}. Ready for Day 1 calibration.`);
  } catch (err) {
    console.error("Reset failed:", err);
    alert(`Could not reset user data: ${err.message || err}`);
  }
});

recordBtn?.addEventListener("click", async () => {
  if (!isRecording) {
    await startRecording();
  } else {
    stopRecording();
  }
});

audioUpload?.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  try {
    const wavBlob = file.name.toLowerCase().endsWith(".wav")
      ? file
      : await convertToWav(file);
    await sendToBackend(wavBlob, "voice.wav");
  } catch (err) {
    console.warn("Browser WAV conversion failed, sending raw file:", err);
    await sendToBackend(file, file.name || "audio.webm");
  } finally {
    audioUpload.value = "";
  }
});

function startVisualizer(stream) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx || !waveCanvas) return;

  try {
    liveAudioCtx = new AudioCtx();
    const source = liveAudioCtx.createMediaStreamSource(stream);
    liveAnalyser = liveAudioCtx.createAnalyser();
    liveAnalyser.fftSize = 256;
    liveAnalyser.smoothingTimeConstant = 0.82;
    source.connect(liveAnalyser);

    waveWrap?.classList.remove("hidden");

    const ctx = waveCanvas.getContext("2d");
    const bufferLength = liveAnalyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const drawFrame = () => {
      if (!liveAnalyser) return;
      liveAnimId = requestAnimationFrame(drawFrame);

      liveAnalyser.getByteTimeDomainData(dataArray);

      let sumSquares = 0;
      for (let i = 0; i < bufferLength; i++) {
        const norm = (dataArray[i] - 128) / 128;
        sumSquares += norm * norm;
      }
      const rms = Math.sqrt(sumSquares / bufferLength);
      if (!reducedMotion && recordCard) {
        const scale = Math.min(1.38, 1 + rms * 2.4);
        recordCard.style.setProperty("--ripple-scale", scale.toFixed(3));
      }

      const width = waveCanvas.width;
      const height = waveCanvas.height;
      ctx.clearRect(0, 0, width, height);

      const isDark = currentTheme === "dark";
      const grad = ctx.createLinearGradient(0, 0, width, 0);
      grad.addColorStop(0, isDark ? "#347C5E" : "#2D6A4F");
      grad.addColorStop(0.5, isDark ? "#E08250" : "#C86D3B");
      grad.addColorStop(1, isDark ? "#469A76" : "#1B4332");

      ctx.lineWidth = 3;
      ctx.strokeStyle = grad;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();

      const sliceWidth = width / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(width, height / 2);
      ctx.stroke();
    };

    drawFrame();
  } catch (err) {
    console.warn("Live waveform visualizer unavailable:", err);
  }
}

function stopVisualizer() {
  if (liveAnimId !== null) {
    cancelAnimationFrame(liveAnimId);
    liveAnimId = null;
  }
  if (liveAudioCtx) {
    liveAudioCtx.close().catch(() => {});
    liveAudioCtx = null;
  }
  liveAnalyser = null;
  if (recordCard) recordCard.style.setProperty("--ripple-scale", "1");
  waveWrap?.classList.add("hidden");
  if (waveCanvas) {
    const ctx = waveCanvas.getContext("2d");
    ctx?.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
  }
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Microphone recording requires an HTTPS link. Use the Upload Audio option or open via HTTPS.");
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    console.error("Microphone error:", err);
    alert("Microphone access was blocked. Allow the mic in your browser, or upload an audio file instead.");
    return;
  }

  mediaRecorder = new MediaRecorder(stream);
  audioChunks = [];

  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) audioChunks.push(e.data);
  };
  mediaRecorder.onstop = async () => {
    stopVisualizer();
    stream.getTracks().forEach((t) => t.stop());
    const mime = mediaRecorder.mimeType || "audio/webm";
    const recorded = new Blob(audioChunks, { type: mime });
    const rawExt = mime.includes("mp4") ? "voice.mp4" : mime.includes("ogg") ? "voice.ogg" : "voice.webm";
    try {
      const wavBlob = await convertToWav(recorded);
      await sendToBackend(wavBlob, "voice.wav");
    } catch (err) {
      console.warn("WAV conversion failed on device, sending raw recording:", err);
      await sendToBackend(recorded, rawExt);
    }
  };

  startVisualizer(stream);
  mediaRecorder.start();
  isRecording = true;
  secondsLeft = 30;
  if (recordBtn) {
    recordBtn.textContent = "Stop & Analyze";
    recordBtn.classList.add("recording");
  }
  updateTimer();

  countdownInterval = setInterval(() => {
    secondsLeft--;
    updateTimer();
    if (secondsLeft <= 0) stopRecording();
  }, 1000);
}

function stopRecording() {
  if (!isRecording) return;
  clearInterval(countdownInterval);
  stopVisualizer();
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  isRecording = false;
  if (recordBtn) {
    recordBtn.textContent = "Start Recording";
    recordBtn.classList.remove("recording");
  }
  secondsLeft = 30;
  updateTimer();
}

function updateTimer() {
  if (!timerDisplay) return;
  const s = String(secondsLeft).padStart(2, "0");
  timerDisplay.textContent = `00:${s}`;
}

async function convertToWav(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) throw new Error("AudioContext unsupported");
  const arrayBuffer = await blob.arrayBuffer();
  const audioCtx = new AudioCtx();
  let audioBuffer;
  try {
    audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
  } finally {
    audioCtx.close().catch(() => {});
  }
  const samples = audioBuffer.getChannelData(0);
  const sampleRate = audioBuffer.sampleRate;

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function formatCleanAdvice(rawText) {
  if (!rawText) return "";
  return rawText
    .replace(/\*\*/g, "")
    .replace(/^\s*[-*]\s+/gm, "• ")
    .replace(/\s+\*\s+/g, "\n• ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

async function fetchAdvice(analysisData, langCode) {
  const fallback =
    langCode === "hi"
      ? "आपकी आवाज़ की जांच पूरी हो गई है। आवाज़ को आराम दें और पर्याप्त पानी पिएं।"
      : "Screening check complete. Rest your voice, stay hydrated, and re-check later if strain persists.";

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 8000);

  try {
    const res = await fetch(ADVICE_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        risk_level: analysisData.risk_level || "green",
        severity_score: analysisData.severity_score ?? 0,
        pitch_hz: analysisData.pitch_hz ?? 0,
        baseline_pitch_hz: analysisData.baseline_pitch_hz ?? 0,
        jitter_pct: analysisData.jitter_pct ?? 0,
        shimmer_pct: analysisData.shimmer_pct ?? 0,
        baseline_samples: analysisData.baseline_samples ?? 0,
        baseline_ready: Boolean(analysisData.baseline_ready),
        language: langCode,
      }),
    });
    if (!res.ok) return fallback;
    const data = await res.json();
    return data.advice || fallback;
  } catch (err) {
    console.warn("Advice request timed out or failed, using fallback:", err);
    return fallback;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function sendToBackend(blob, filename = "voice.wav") {
  loadingState?.classList.remove("hidden");
  resultSection?.classList.add("hidden");

  const langCode = getBackendLangCode();
  const formData = new FormData();
  formData.append("file", blob, filename);
  formData.append("set_baseline", String(Boolean(setBaselineCheckbox?.checked)));
  formData.append("language", langCode);
  formData.append("voice_profile", voiceProfileSelect?.value || "auto");
  formData.append("username", currentUsername);

  try {
    const res = await fetch(ANALYZE_URL, { method: "POST", body: formData });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errJson = await res.json();
        if (errJson.detail) detail = `${detail}: ${errJson.detail}`;
      } catch (_) {
        const errText = await res.text();
        if (errText) detail = `${detail}: ${errText.slice(0, 140)}`;
      }
      throw new Error(detail);
    }
    const data = await res.json();

    renderResult({ ...data, advice: "Generating personalized advice..." });
    loadingState?.classList.add("hidden");

    const advice = await fetchAdvice(data, langCode);
    const cleanedAdvice = formatCleanAdvice(advice);
    if (adviceText) {
      adviceText.style.whiteSpace = "pre-line";
      adviceText.textContent = cleanedAdvice;
    }
    speakAdvice(cleanedAdvice);
  } catch (err) {
    alert(`Backend error: ${err.message || err}`);
    console.error(err);
  } finally {
    loadingState?.classList.add("hidden");
  }
}

function animateMetricCountUp(el, rawValue, durationMs = 800) {
  if (!el) return;
  const target = Number(rawValue);
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (!Number.isFinite(target) || reducedMotion) {
    el.textContent = rawValue;
    return;
  }

  const str = String(rawValue);
  const dotIdx = str.indexOf(".");
  const decimals = dotIdx === -1 ? 0 : str.length - dotIdx - 1;
  const startTime = performance.now();

  const step = (now) => {
    const elapsed = now - startTime;
    const progress = Math.min(1, elapsed / durationMs);
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = target * eased;

    if (progress < 1) {
      el.textContent = current.toFixed(decimals);
      requestAnimationFrame(step);
    } else {
      el.textContent = rawValue;
    }
  };

  el.textContent = (0).toFixed(decimals);
  requestAnimationFrame(step);
}

function renderResult(data) {
  resultSection?.classList.remove("hidden");

  const risk = String(data.risk_level || "green").toLowerCase();
  const severityNum = Number(data.severity_score ?? 0);
  const samples = Number(data.baseline_samples ?? 0);
  const required = Number(data.baseline_days_required ?? 3);

  if (statusBadge) {
    if (risk === "calibrating") {
      statusBadge.textContent = `CALIBRATING (DAY ${Math.min(samples, required)}/${required})`;
      statusBadge.className = "badge calibrating";
    } else {
      statusBadge.textContent = risk.toUpperCase();
      statusBadge.className = `badge ${risk}`;
    }
  }

  updateBaselineBadge(data.baseline_pitch_hz, samples, data.baseline_ready);

  const cleanedAdvice = formatCleanAdvice(data.advice || "");
  if (adviceText) {
    adviceText.style.whiteSpace = "pre-line";
    adviceText.textContent = cleanedAdvice;
  }

  const severityEl = document.getElementById("severityVal");
  if (risk === "calibrating" && severityEl) {
    severityEl.textContent = "--";
  } else {
    animateMetricCountUp(severityEl, severityNum.toFixed(1), 800);
  }

  animateMetricCountUp(document.getElementById("pitchVal"), data.pitch_hz ?? 0, 800);
  animateMetricCountUp(document.getElementById("jitterVal"), data.jitter_pct ?? 0, 800);
  animateMetricCountUp(document.getElementById("shimmerVal"), data.shimmer_pct ?? 0, 800);

  if (window.renderTrendChart) {
    window.renderTrendChart(data.history || [], {
      pitch_hz: data.pitch_hz,
      jitter_pct: data.jitter_pct,
      shimmer_pct: data.shimmer_pct,
      severity_score: data.severity_score,
    });
  }
}

function setSpeakingState(active) {
  if (!adviceWrap) return;
  adviceWrap.classList.toggle("speaking", Boolean(active));
}

function speakAdvice(text) {
  if (!("speechSynthesis" in window) || !text) {
    setSpeakingState(false);
    return;
  }
  window.speechSynthesis.cancel();
  setSpeakingState(false);

  const utter = new SpeechSynthesisUtterance(text);
  const langMap = { English: "en-IN", Hindi: "hi-IN", Tamil: "ta-IN" };
  utter.lang = langMap[languageSelect?.value] || "en-IN";

  utter.onstart = () => setSpeakingState(true);
  utter.onend = () => setSpeakingState(false);
  utter.onerror = () => setSpeakingState(false);

  window.speechSynthesis.speak(utter);
}

speakBtn?.addEventListener("click", () => speakAdvice(adviceText?.textContent || ""));