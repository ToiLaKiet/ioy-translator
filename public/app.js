const sourceLanguage = document.querySelector("#source-language");
const targetLanguage = document.querySelector("#target-language");
const sourceLabel = document.querySelector("#source-label");
const targetLabel = document.querySelector("#target-label");
const sourceText = document.querySelector("#source-text");
const translatedText = document.querySelector("#translated-text");
const status = document.querySelector("#status");
const listenButton = document.querySelector("#listen-button");
const buttonLabel = document.querySelector("#button-label");
const clearButton = document.querySelector("#clear-button");

const SpeechRecognition = window.SpeechRecognition ?? window.webkitSpeechRecognition;
let recognition;
let listening = false;
let restartAfterLanguageChange = false;
let transcript = "";
let stableTranscript = "";
let translationTimer;
let translationRequest = 0;
let translationController;

function setStatus(message) {
  status.textContent = message;
}

function updateLanguageLabels() {
  sourceLabel.textContent = sourceLanguage.selectedOptions[0].textContent;
  targetLabel.textContent = targetLanguage.selectedOptions[0].textContent;
}

function showTranscript(text) {
  sourceText.textContent = text || "Your words will appear here…";
  sourceText.classList.toggle("placeholder", !text);
}

function showTranslation(text) {
  translatedText.textContent = text || "Your translation will appear here…";
  translatedText.classList.toggle("placeholder", !text);
}

function scheduleTranslation(text) {
  clearTimeout(translationTimer);
  translationController?.abort();
  if (!text.trim()) {
    showTranslation("");
    return;
  }
  translationTimer = setTimeout(() => translate(text), 450);
}

async function translate(text) {
  const requestId = ++translationRequest;
  translationController = new AbortController();
  setStatus("Translating…");
  try {
    const response = await fetch("/api/translate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        q: text,
        source: sourceLanguage.value.slice(0, 2).toLowerCase(),
        target: targetLanguage.value,
      }),
      signal: translationController.signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Translation failed.");
    if (requestId !== translationRequest) return;
    showTranslation(result.translatedText);
    setStatus(listening ? "Listening and translating" : "Translation ready");
  } catch (error) {
    if (error.name === "AbortError" || requestId !== translationRequest) return;
    setStatus(error.message);
  }
}

function setListeningState(active) {
  listening = active;
  listenButton.classList.toggle("is-listening", active);
  listenButton.setAttribute("aria-pressed", String(active));
  buttonLabel.textContent = active ? "Stop listening" : "Start listening";
}

function startListening() {
  if (!SpeechRecognition) {
    setStatus("Speech recognition is not supported in this browser.");
    return;
  }
  const sessionRecognition = new SpeechRecognition();
  recognition = sessionRecognition;
  stableTranscript = transcript;
  sessionRecognition.lang = sourceLanguage.value;
  sessionRecognition.continuous = true;
  sessionRecognition.interimResults = true;
  sessionRecognition.onstart = () => {
    setListeningState(true);
    setStatus("Listening… speak naturally");
  };
  sessionRecognition.onresult = (event) => {
    let interimTranscript = "";
    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      const result = event.results[index];
      if (result.isFinal) stableTranscript = `${stableTranscript} ${result[0].transcript}`.trim();
      else interimTranscript += result[0].transcript;
    }
    transcript = `${stableTranscript} ${interimTranscript}`.trim();
    showTranscript(transcript);
    scheduleTranslation(transcript);
  };
  sessionRecognition.onerror = (event) => {
    const messages = {
      "not-allowed": "Microphone access was denied. Allow access in your browser settings.",
      "service-not-allowed": "Your browser does not allow speech recognition.",
      "no-speech": "No speech detected. Try speaking again.",
      network: "Speech recognition is unavailable. Check your connection.",
    };
    if (event.error !== "no-speech") setListeningState(false);
    setStatus(messages[event.error] || `Speech recognition error: ${event.error}.`);
  };
  sessionRecognition.onend = () => {
    if (restartAfterLanguageChange) {
      restartAfterLanguageChange = false;
      startListening();
      return;
    }
    if (listening) {
      startListening();
    }
  };
  try {
    sessionRecognition.start();
  } catch {
    setListeningState(false);
    setStatus("Could not start listening. Check microphone permissions.");
  }
}

function stopListening() {
  setListeningState(false);
  recognition?.stop();
  setStatus(transcript ? "Listening stopped" : "Ready when you are");
}

listenButton.addEventListener("click", () => {
  if (listening) stopListening();
  else startListening();
});

clearButton.addEventListener("click", () => {
  transcript = "";
  stableTranscript = "";
  clearTimeout(translationTimer);
  translationController?.abort();
  translationRequest += 1;
  showTranscript("");
  showTranslation("");
  setStatus(listening ? "Listening… speak naturally" : "Ready when you are");
});

sourceLanguage.addEventListener("change", () => {
  updateLanguageLabels();
  if (listening) {
    restartAfterLanguageChange = true;
    setListeningState(false);
    recognition.stop();
  }
});

targetLanguage.addEventListener("change", () => {
  updateLanguageLabels();
  if (transcript) scheduleTranslation(transcript);
});

updateLanguageLabels();
