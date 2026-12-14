const API_URL = "http://127.0.0.1:8000/analyze";

const recordBtn = document.getElementById("recordBtn");
const audioUpload = document.getElementById("audioUpload");
const timerDisplay = document.getElementById("timerDisplay");
const loadingState = document.getElementById("loadingState");
const resultSection = document.getElementById("resultSection");
const statusBadge = document.getElementById("statusBadge");
const adviceText = document.getElementById("adviceText");
const speakBtn = document.getElementById("speakBtn");
const languageSelect = document.getElementById("languageSelect");

let mediaRecorder;
let audioChunks = [];
let countdownInterval;
let secondsLeft = 30;
let isRecording = false;

recordBtn.addEventListener("click", async () => {
  if (!isRecording) {
    await startRecording();
  } else {
    stopRecording();
  }
});

audioUpload?.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  try {
    const wavBlob = file.name.toLowerCase().endsWith(".wav")
      ? file
      : await convertToWav(file);
    await sendToBackend(wavBlob);
  } catch (err) {
    console.warn("Browser WAV conversion failed, sending raw file:", err);
    await sendToBackend(file);
  } finally {
    audioUpload.value = "";
  }
});

async function startRecording() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  mediaRecorder = new MediaRecorder(stream);
  audioChunks = [];

  mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
  mediaRecorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    const webmBlob = new Blob(audioChunks, { type: "audio/webm" });
    const wavBlob = await convertToWav(webmBlob);
    sendToBackend(wavBlob);
  };

  mediaRecorder.start();
  isRecording = true;
  secondsLeft = 30;
  recordBtn.textContent = "Stop & Analyze";
  recordBtn.classList.add("recording");
  updateTimer();

  countdownInterval = setInterval(() => {
    secondsLeft--;
    updateTimer();
    if (secondsLeft <= 0) stopRecording();
  }, 1000);
}

function stopRecording() {
  clearInterval(countdownInterval);
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  isRecording = false;
  recordBtn.textContent = "Start Recording";
  recordBtn.classList.remove("recording");
}

function updateTimer() {
  const s = String(secondsLeft).padStart(2, "0");
  timerDisplay.textContent = `00:${s}`;
}

async function convertToWav(blob) {
  const arrayBuffer = await blob.arrayBuffer();
  const audioCtx = new AudioContext();
  const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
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

async function sendToBackend(blob) {
  loadingState.classList.remove("hidden");
  resultSection.classList.add("hidden");

  const formData = new FormData();
  formData.append("audio", blob, "voice.wav");
  formData.append("language", languageSelect.value);

  try {
    const res = await fetch(API_URL, { method: "POST", body: formData });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    alert("Backend error: check your uvicorn terminal.");
    console.error(err);
  } finally {
    loadingState.classList.add("hidden");
  }
}

function renderResult(data) {
  resultSection.classList.remove("hidden");
  statusBadge.textContent = data.severity.toUpperCase();
  statusBadge.className = `badge ${data.severity}`;
  adviceText.textContent = data.advice;

  document.getElementById("pitchVal").textContent = data.features.pitch_hz;
  document.getElementById("jitterVal").textContent = data.features.jitter_pct;
  document.getElementById("shimmerVal").textContent = data.features.shimmer_pct;

  if (window.renderTrendChart) {
    window.renderTrendChart(data.history, data.features);
  }
  speakAdvice(data.advice);
}

function speakAdvice(text) {
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  const langMap = { English: "en-IN", Hindi: "hi-IN", Tamil: "ta-IN" };
  utter.lang = langMap[languageSelect.value] || "en-IN";
  window.speechSynthesis.speak(utter);
}

speakBtn.addEventListener("click", () => speakAdvice(adviceText.textContent));