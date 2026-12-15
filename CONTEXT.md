# Eco de Salud — Shared Variables & API Contract (`context.md`)

> **Rule for all teammates:** Do NOT rename any JSON key, DOM ID, CSS class, or shared function listed below without updating this file and telling the team.

---

## 1. Environment & Ports
| Item | Exact Value |
| :--- | :--- |
| **Backend URL** | `http://127.0.0.1:8000` |
| **Frontend URL** | `http://localhost:5500` |
| **Analyze Endpoint** | `POST http://127.0.0.1:8000/analyze` |
| **Env Variable** | `GEMINI_API_KEY` (stored in local `.env`, never committed) |
| **Launcher Script** | `./start.sh` |

---

## 2. Backend API Contract (`POST /analyze`)

### Request (`multipart/form-data`)
| Field Name | Type | Allowed Values / Notes |
| :--- | :--- | :--- |
| `audio` | `File` (`.wav`) | Uploaded as `"voice.wav"` (from mic or `#audioUpload`) |
| `language` | `string` | `"English"`, `"Hindi"`, `"Tamil"` |

### Response (`application/json`)
```json
{
  "severity": "green",
  "advice": "Your voice metrics look stable today.",
  "features": {
    "pitch_hz": 145.2,
    "jitter_pct": 0.42,
    "shimmer_pct": 2.15
  },
  "history": []
}
```

| JSON Key | Type | Notes |
| :--- | :--- | :--- |
| `severity` | `string` | Must be lowercase: `"green"`, `"amber"`, or `"red"` |
| `advice` | `string` | Spoken aloud via Web Speech API and shown in `#adviceText` |
| `features.pitch_hz` | `number` | Displayed in `#pitchVal` |
| `features.jitter_pct` | `number` | Displayed in `#jitterVal` |
| `features.shimmer_pct` | `number` | Displayed in `#shimmerVal` |
| `history` | `array` | Passed directly into `window.renderTrendChart(data.history, data.features)` |

---

## 3. Frontend DOM IDs (`frontend/index.html` & `frontend/mic.js`)
| Element ID | Tag | Purpose |
| :--- | :--- | :--- |
| `languageSelect` | `<select>` | Language dropdown (`English`, `Hindi`, `Tamil`) |
| `recordingPrompt` | `<p>` | Instructions for the user |
| `timerDisplay` | `<div>` | Countdown timer (`00:30` → `00:00`) |
| `recordBtn` | `<button>` | Starts/stops live mic recording |
| `audioUpload` | `<input type="file">` | Noisy-room `.wav` / audio file upload fallback |
| `loadingState` | `<div>` | Shown while waiting for `/analyze` |
| `resultSection` | `<section>` | Hidden until backend returns data |
| `statusBadge` | `<span>` | Displays `data.severity.toUpperCase()` |
| `speakBtn` | `<button>` | Replays `adviceText` via TTS |
| `adviceText` | `<p>` | Displays `data.advice` |
| `pitchVal` | `<strong>` | Displays `data.features.pitch_hz` |
| `jitterVal` | `<strong>` | Displays `data.features.jitter_pct` |
| `shimmerVal` | `<strong>` | Displays `data.features.shimmer_pct` |
| `trendChart` | `<canvas>` | Target canvas for Chart.js |

---

## 4. CSS Classes (`frontend/style.css`)
| Class Name | Used On | Purpose |
| :--- | :--- | :--- |
| `.hidden` | `#loadingState`, `#resultSection` | Toggles visibility (`display: none`) |
| `.recording` | `#recordBtn` | Active recording button state |
| `.badge` | `#statusBadge` | Base severity badge styling |
| `.green` / `.amber` / `.red` | `#statusBadge` | Dynamically applied via `badge ${data.severity}` |
| `.upload-fallback` | Upload wrapper `<div>` | Styles the file upload fallback section |
| `.container`, `.card`, `.metrics`, `.chart-wrap`, `.result-header`, `.subtitle`, `.disclaimer` | Layout elements | Core page layout |

---

## 5. Shared JavaScript Functions & Constants
| File | Name | Signature / Value |
| :--- | :--- | :--- |
| `frontend/mic.js` | `API_URL` | `"http://127.0.0.1:8000/analyze"` |
| `frontend/mic.js` | `sendToBackend` | `async function sendToBackend(blob)` |
| `frontend/mic.js` | `renderResult` | `function renderResult(data)` |
| `frontend/mic.js` | `convertToWav` | `async function convertToWav(blob)` |
| `frontend/mic.js` | `speakAdvice` | `function speakAdvice(text)` |
| `frontend/chart.js` | `window.renderTrendChart` | `window.renderTrendChart(history, features)` |

### TTS Language Map (`mic.js`)
* `English` → `"en-IN"`
* `Hindi` → `"hi-IN"`
* `Tamil` → `"ta-IN"`