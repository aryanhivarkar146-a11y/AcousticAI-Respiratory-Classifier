/**
 * AcousticAI — Frontend Application Logic
 * Offline Edge-AI Respiratory Classification UI
 */

const API_BASE_URL = "http://127.0.0.1:8000";

// Global Application State
let selectedAudioFile = null;
let mediaRecorder = null;
let audioChunks = [];
let recordTimerInterval = null;
let recordSeconds = 0;
let audioContext = null;
let analyserNode = null;
let animFrameId = null;

// DOM Element References
const backendStatusPill = document.getElementById("backendStatusPill");
const backendStatusText = document.getElementById("backendStatusText");
const deviceText = document.getElementById("deviceText");

const tabUpload = document.getElementById("tabUpload");
const tabRecord = document.getElementById("tabRecord");
const contentUpload = document.getElementById("contentUpload");
const contentRecord = document.getElementById("contentRecord");

const dropZone = document.getElementById("dropZone");
const audioFileInput = document.getElementById("audioFileInput");
const fileBanner = document.getElementById("fileBanner");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const removeFileBtn = document.getElementById("removeFileBtn");

const recordBtn = document.getElementById("recordBtn");
const stopRecordBtn = document.getElementById("stopRecordBtn");
const recordTimer = document.getElementById("recordTimer");
const visualizerCanvas = document.getElementById("visualizerCanvas");

const playerContainer = document.getElementById("playerContainer");
const audioPreview = document.getElementById("audioPreview");

const symptomAccordionHeader = document.getElementById("symptomAccordionHeader");
const symptomAccordionBody = document.getElementById("symptomAccordionBody");
const accordionCaret = document.getElementById("accordionCaret");

const chkFever = document.getElementById("chkFever");
const chkDyspnea = document.getElementById("chkDyspnea");
const chkChestPain = document.getElementById("chkChestPain");
const numDuration = document.getElementById("numDuration");

const analyzeBtn = document.getElementById("analyzeBtn");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const loadingStatusText = document.getElementById("loadingStatusText");
const resultsContainer = document.getElementById("resultsContainer");

const predictedClassTitle = document.getElementById("predictedClassTitle");
const confidenceBadge = document.getElementById("confidenceBadge");
const classDescriptionText = document.getElementById("classDescriptionText");

const valNormal = document.getElementById("valNormal");
const valWheeze = document.getElementById("valWheeze");
const valCrackle = document.getElementById("valCrackle");
const valWheezeCrackle = document.getElementById("valWheezeCrackle");

const barNormal = document.getElementById("barNormal");
const barWheeze = document.getElementById("barWheeze");
const barCrackle = document.getElementById("barCrackle");
const barWheezeCrackle = document.getElementById("barWheezeCrackle");

const triageCard = document.getElementById("triageCard");
const riskBadge = document.getElementById("riskBadge");
const advisoryText = document.getElementById("advisoryText");
const flagsContainer = document.getElementById("flagsContainer");

const specModelVer = document.getElementById("specModelVer");
const specLatency = document.getElementById("specLatency");
const specGate = document.getElementById("specGate");

// Class descriptions dictionary
const CLASS_DESCRIPTIONS = {
  "normal": "Breath sound characteristics are consistent with normal vesicular airflow.",
  "wheeze": "Continuous high-pitched musical sound detected, indicating airway narrowing.",
  "crackle": "Discontinuous explosive popping sounds detected, associated with fluid or lung tissue changes.",
  "wheeze_crackle": "Complex respiratory pattern containing both continuous wheezing and discontinuous crackles."
};


// ============================================================
// Initialization & Health Check
// ============================================================

document.addEventListener("DOMContentLoaded", () => {
  checkBackendHealth();
  setupEventListeners();
  setupDragAndDrop();
});

async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (res.ok) {
      const data = await res.json();
      backendStatusPill.querySelector(".status-dot").style.backgroundColor = "#10b981";
      backendStatusText.textContent = `Edge Engine Ready (${data.model_version})`;
      deviceText.textContent = `Local ${data.device.toUpperCase()}`;
    } else {
      throw new Error("Health check failed");
    }
  } catch (err) {
    backendStatusPill.querySelector(".status-dot").style.backgroundColor = "#ef4444";
    backendStatusPill.querySelector(".status-dot").classList.remove("pulsing");
    backendStatusText.textContent = "Backend Offline (Start Uvicorn)";
  }
}


// ============================================================
// Event Listeners & Tabs
// ============================================================

function setupEventListeners() {
  // Tab switching
  tabUpload.addEventListener("click", () => switchTab("upload"));
  tabRecord.addEventListener("click", () => switchTab("record"));

  // File selection
  audioFileInput.addEventListener("change", handleFileSelect);
  removeFileBtn.addEventListener("click", clearAudioFile);

  // Recorder buttons
  recordBtn.addEventListener("click", startRecording);
  stopRecordBtn.addEventListener("click", stopRecording);

  // Symptom Accordion toggle
  symptomAccordionHeader.addEventListener("click", () => {
    symptomAccordionBody.classList.toggle("hidden");
    accordionCaret.classList.toggle("ph-caret-up");
    accordionCaret.classList.toggle("ph-caret-down");
  });

  // Analyze Button
  analyzeBtn.addEventListener("click", runAnalysis);
}

function switchTab(mode) {
  if (mode === "upload") {
    tabUpload.classList.add("active");
    tabRecord.classList.remove("active");
    contentUpload.classList.remove("hidden");
    contentRecord.classList.add("hidden");
  } else {
    tabRecord.classList.add("active");
    tabUpload.classList.remove("active");
    contentRecord.classList.remove("hidden");
    contentUpload.classList.add("hidden");
  }
}


// ============================================================
// Drag and Drop & File Handling
// ============================================================

function setupDragAndDrop() {
  ["dragenter", "dragover", "dragleave", "drop"].forEach(eventName => {
    dropZone.addEventListener(eventName, preventDefaults, false);
  });

  function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
  }

  ["dragenter", "dragover"].forEach(eventName => {
    dropZone.addEventListener(eventName, () => dropZone.classList.add("dragover"), false);
  });

  ["dragleave", "drop"].forEach(eventName => {
    dropZone.addEventListener(eventName, () => dropZone.classList.remove("dragover"), false);
  });

  dropZone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length > 0) {
      audioFileInput.files = files;
      handleFileSelect();
    }
  });
}

function handleFileSelect() {
  const file = audioFileInput.files[0];
  if (!file) return;

  selectedAudioFile = file;
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);

  dropZone.classList.add("hidden");
  fileBanner.classList.remove("hidden");

  // Load preview
  const url = URL.createObjectURL(file);
  audioPreview.src = url;
  playerContainer.classList.remove("hidden");

  analyzeBtn.disabled = false;
}

function clearAudioFile() {
  selectedAudioFile = null;
  audioFileInput.value = "";
  fileBanner.classList.add("hidden");
  dropZone.classList.remove("hidden");
  playerContainer.classList.add("hidden");
  audioPreview.src = "";
  analyzeBtn.disabled = true;
}

function formatBytes(bytes) {
  if (bytes === 0) return "0 Bytes";
  const k = 1024;
  const sizes = ["Bytes", "KB", "MB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
}


// ============================================================
// Live Microphone Recording & Canvas Visualizer
// ============================================================

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    
    mediaRecorder = new MediaRecorder(stream);
    
    // Audio Visualizer Setup
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    analyserNode = audioContext.createAnalyser();
    const sourceNode = audioContext.createMediaStreamSource(stream);
    sourceNode.connect(analyserNode);
    analyserNode.fftSize = 64;

    drawVisualizer();

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };

    mediaRecorder.onstop = () => {
      const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
      selectedAudioFile = new File([audioBlob], "live_recording.wav", { type: "audio/wav" });
      
      const url = URL.createObjectURL(audioBlob);
      audioPreview.src = url;
      playerContainer.classList.remove("hidden");
      analyzeBtn.disabled = false;

      // Stop mic track
      stream.getTracks().forEach(track => track.stop());
      cancelAnimationFrame(animFrameId);
    };

    mediaRecorder.start();
    recordBtn.classList.add("hidden");
    stopRecordBtn.classList.remove("hidden");

    // Timer countdown 3s
    recordSeconds = 3;
    recordTimer.textContent = `00:03`;
    
    recordTimerInterval = setInterval(() => {
      recordSeconds--;
      recordTimer.textContent = `00:0${recordSeconds}`;
      if (recordSeconds <= 0) {
        stopRecording();
      }
    }, 1000);

  } catch (err) {
    alert("Microphone access denied or unsupported: " + err.message);
  }
}

function stopRecording() {
  if (recordTimerInterval) clearInterval(recordTimerInterval);
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  recordBtn.classList.remove("hidden");
  stopRecordBtn.classList.add("hidden");
  recordTimer.textContent = "00:00";
}

function drawVisualizer() {
  if (!analyserNode) return;
  const canvasCtx = visualizerCanvas.getContext("2d");
  const bufferLength = analyserNode.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);

  function render() {
    animFrameId = requestAnimationFrame(render);
    analyserNode.getByteFrequencyData(dataArray);

    canvasCtx.fillStyle = "rgba(0, 0, 0, 0.4)";
    canvasCtx.fillRect(0, 0, visualizerCanvas.width, visualizerCanvas.height);

    const barWidth = (visualizerCanvas.width / bufferLength) * 2.5;
    let x = 0;

    for (let i = 0; i < bufferLength; i++) {
      const barHeight = (dataArray[i] / 255) * visualizerCanvas.height;

      canvasCtx.fillStyle = "#00f2fe";
      canvasCtx.fillRect(x, visualizerCanvas.height - barHeight, barWidth, barHeight);

      x += barWidth + 2;
    }
  }

  render();
}


// ============================================================
// API Prediction & Results Rendering
// ============================================================

async function runAnalysis() {
  if (!selectedAudioFile) return;

  // Show loading state
  emptyState.classList.add("hidden");
  resultsContainer.classList.add("hidden");
  loadingState.classList.remove("hidden");
  analyzeBtn.disabled = true;

  try {
    const formData = new FormData();
    formData.append("file", selectedAudioFile);

    // Symptoms JSON
    const symptomsObj = {
      fever: chkFever.checked,
      shortness_of_breath: chkDyspnea.checked,
      chest_pain: chkChestPain.checked,
      symptom_duration_days: parseInt(numDuration.value) || 0
    };
    formData.append("symptoms_json", JSON.stringify(symptomsObj));

    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      throw new Error(`Server returned error ${response.status}`);
    }

    const data = await response.json();
    
    // Hide loading
    loadingState.classList.add("hidden");

    if (!data.accepted) {
      alert(`Audio Rejected by Stage-1 Gate:\n${data.gating.reason}`);
      emptyState.classList.remove("hidden");
      analyzeBtn.disabled = false;
      return;
    }

    // Render Results
    renderResults(data);
    resultsContainer.classList.remove("hidden");

  } catch (err) {
    loadingState.classList.add("hidden");
    emptyState.classList.remove("hidden");
    alert("Analysis Failed: " + err.message);
  } finally {
    analyzeBtn.disabled = false;
  }
}

function renderResults(data) {
  const topClass = data.predicted_class || "normal";
  const confidencePct = (data.confidence * 100).toFixed(1);

  // Hero Card
  predictedClassTitle.textContent = topClass.replace("_", " + ");
  confidenceBadge.textContent = `${confidencePct}% Confidence`;
  classDescriptionText.textContent = CLASS_DESCRIPTIONS[topClass] || "";

  // Probabilities
  const probs = data.class_probabilities || {};
  
  const pNorm = (probs.normal * 100) || 0;
  const pWheeze = (probs.wheeze * 100) || 0;
  const pCrack = (probs.crackle * 100) || 0;
  const pWC = (probs.wheeze_crackle * 100) || 0;

  valNormal.textContent = `${pNorm.toFixed(1)}%`;
  valWheeze.textContent = `${pWheeze.toFixed(1)}%`;
  valCrackle.textContent = `${pCrack.toFixed(1)}%`;
  valWheezeCrackle.textContent = `${pWC.toFixed(1)}%`;

  barNormal.style.width = `${pNorm}%`;
  barWheeze.style.width = `${pWheeze}%`;
  barCrackle.style.width = `${pCrack}%`;
  barWheezeCrackle.style.width = `${pWC}%`;

  // Triage Risk Badge & Advisory
  const risk = (data.risk_level || "LOW").toLowerCase();
  riskBadge.className = `risk-badge ${risk}`;
  riskBadge.textContent = `${risk.toUpperCase()} RISK`;

  triageCard.className = `triage-card ${risk}`;
  advisoryText.textContent = data.advisory || "";

  // Triage Flags
  flagsContainer.innerHTML = "";
  (data.triage_flags || []).forEach(flag => {
    const tag = document.createElement("span");
    tag.className = "flag-tag";
    tag.textContent = flag;
    flagsContainer.appendChild(tag);
  });

  // Specs
  specModelVer.textContent = data.model_version;
  specLatency.textContent = `${data.processing_time_ms} ms`;
  specGate.textContent = data.gating.passed ? "PASSED" : "FAILED";
}
