const API = 'http://127.0.0.1:8765';
const $ = (id) => document.getElementById(id);
const invoke = window.__TAURI__?.core?.invoke;
const colorScheme = window.matchMedia('(prefers-color-scheme: light)');

function applyCaptionPreferences() {
  document.documentElement.dataset.captionSize = localStorage.getItem('caption-size') === 'large' ? 'large' : 'standard';
  document.documentElement.dataset.captionDensity = localStorage.getItem('caption-density') === 'compact' ? 'compact' : 'comfortable';
}

applyCaptionPreferences();
window.addEventListener('storage', (event) => {
  if (event.key === 'caption-size' || event.key === 'caption-density') applyCaptionPreferences();
});

function applyThemePreference() {
  const savedPreference = localStorage.getItem('theme-preference');
  const preference = ['system', 'light', 'dark'].includes(savedPreference) ? savedPreference : 'system';
  const theme = preference === 'system'
    ? (colorScheme.matches ? 'light' : 'dark')
    : preference;
  document.documentElement.dataset.theme = theme;
  $('menubar-logo').src = theme === 'dark' ? './assets/app-icon-dark.svg' : './assets/app-icon-light.svg';
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#101722' : '#edf1f2';
}

colorScheme.addEventListener('change', () => {
  if ((localStorage.getItem('theme-preference') || 'system') === 'system') applyThemePreference();
});

let serviceStatus;
let settingsPending = false;
let settingsRevision = 0;
let statusRequest = 0;
let socket;
let capture;
let captureTransition = false;
let reconnectTimer;
const transcriptCards = new Map();
const liveSourceStates = new Map();
const liveStatusWaiters = new Map();
let systemAudioCaptureError;
let systemAudioCaptureInfo;
let systemAudioSignalTimer;

function setMessage(message, isError = false) {
  const element = $('listen-message');
  element.textContent = message;
  element.classList.toggle('error', isError);
}

function setListening(source) {
  const listening = Boolean(source);
  const button = $('listen-button');
  const state = $('listen-state');
  button.textContent = listening ? 'Stop listening' : 'Start listening';
  $('audio-source').disabled = listening;
  if (!listening) {
    $('audio-source').value = localStorage.getItem('live-audio-source') === 'system' ? 'system' : 'microphone';
    updateMicReplacementControls();
  }
  $('translation-direction').disabled = listening;
  $('replace-microphone').disabled = listening || !hasVoice() || serviceStatus?.speech_output === false;
  $('mic-output-device').disabled = listening || !Boolean($('mic-output-device').value);
  state.textContent = listening ? 'Listening' : serviceStatus?.ready ? 'Ready' : 'Setup needed';
  state.classList.toggle('ready', listening || Boolean(serviceStatus?.ready));
}

function modelsReady(status = serviceStatus) {
  const direction = $('translation-direction').value;
  if (Array.isArray(status?.ready_directions)) return status.ready_directions.includes(direction);
  return false;
}

function hasVoice() {
  const value = serviceStatus?.models?.[$('translation-direction').value === 'en-ru' ? 'tts_ru' : 'tts'];
  return Boolean(value && value !== 'model files missing' && value !== 'download required');
}

for (const [id, key] of [['whisper-refinement', 'whisper_refinement'], ['speech-output', 'speech_output']]) {
  $(id).addEventListener('change', async () => {
    if (settingsPending || !serviceStatus) return;
    const value = $(id).checked;
    settingsPending = true;
    settingsRevision++;
    $('voice-options-status').textContent = 'Saving processing settings…';
    updateAvailability();
    try {
      const response = await fetch(`${API}/api/settings/advanced`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ [key]: value }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Could not save processing settings.');
      serviceStatus[key] = value;
      await refreshStatus();
      $('voice-options-status').textContent = 'Changes apply next time you start listening.';
    } catch (error) {
      $('voice-options-status').textContent = error.message || 'Could not save processing settings.';
    } finally {
      settingsPending = false;
      settingsRevision++;
      updateAvailability();
    }
  });
}
$('open-models').addEventListener('click', async () => {
  localStorage.setItem('open-models-request', String(Date.now()));
  await openMainWindow();
});

function updateAvailability() {
  const ready = modelsReady();
  const busy = ['downloading', 'warming'].includes(serviceStatus?.model_setup?.state);
  const external = Boolean(serviceStatus?.live_audio_active && !capture && !captureTransition);
  const button = $('listen-button');
  button.disabled = captureTransition || settingsPending || external || (!capture && (busy || (!ready && !serviceStatus)));
  button.textContent = captureTransition ? 'Starting…' : capture ? 'Stop listening'
    : external ? 'Listening in full app' : ready ? 'Start listening' : 'Open app for setup';
  button.setAttribute('aria-pressed', String(Boolean(capture && !captureTransition)));
  $('listen-state').textContent = capture ? 'Listening' : busy ? 'Preparing…'
    : ready ? hasVoice() && serviceStatus?.speech_output !== false ? 'Ready' : 'Captions only' : serviceStatus ? 'Setup needed' : 'Starting…';
  $('listen-state').classList.toggle('ready', ready);
  $('audio-source').disabled = Boolean(capture || captureTransition || external);
  $('translation-direction').disabled = Boolean(capture || captureTransition || external);
  $('replace-microphone').disabled = Boolean(capture || captureTransition || settingsPending || !hasVoice() || serviceStatus?.speech_output === false);
  const optionsDisabled = Boolean(!serviceStatus || settingsPending || capture || captureTransition || serviceStatus?.live_audio_active || busy);
  for (const [id, key] of [['whisper-refinement', 'whisper_refinement'], ['speech-output', 'speech_output']]) {
    if (!settingsPending) $(id).checked = serviceStatus?.[key] !== false;
    $(id).disabled = optionsDisabled;
  }
  $('optional-model-note').hidden = !serviceStatus || !(
    (serviceStatus.whisper_refinement !== false && serviceStatus.models?.stt === 'download required') ||
    (serviceStatus.speech_output !== false && !hasVoice())
  );
  updateMicReplacementControls();
  showEmptyTranscript();
}

async function refreshStatus() {
  const request = ++statusRequest;
  const revision = settingsRevision;
  try {
    const response = await fetch(`${API}/api/status`, { cache: 'no-store' });
    if (!response.ok) throw new Error('Local service is unavailable.');
    const status = await response.json();
    if (request !== statusRequest || revision !== settingsRevision) return;
    serviceStatus = status;
    updateAvailability();
    if (!capture && !captureTransition) {
      if (!modelsReady()) setMessage('Open the full app to prepare models for this direction.');
      else setMessage('');
    }
  } catch {
    serviceStatus = undefined;
    if (!capture && !captureTransition) {
      $('listen-button').disabled = true;
      $('listen-button').textContent = 'Starting speech service…';
      $('listen-state').textContent = 'Starting…';
      setMessage('Connecting to the local speech service.');
    }
  }
}

function connectSocket() {
  socket = new WebSocket(`ws://${new URL(API).host}/ws`);
  socket.onmessage = (message) => {
    let event;
    try { event = JSON.parse(message.data); } catch { return; }
    if (event.type === 'transcript' || event.type === 'transcript_partial') {
      if (String(event.speaker_id || '').startsWith('live-')) addTranscript(event);
    } else if (event.type === 'transcript_audio') {
      addTranscriptAudio(event);
    } else if (event.type === 'transcript_discard') {
      discardTranscript(event);
    } else if (event.type === 'live_status') {
      if (isStaleLiveStatus(event)) return;
      recordLiveStatus(event);
      if (event.source === capture?.source) {
        if (event.state === 'audio_detected') {
          capture.audioDetected = true;
          clearTimeout(systemAudioSignalTimer);
          setMessage('Computer audio detected.');
        } else if (event.state === 'audio_stream') {
          capture.audioStream = true;
          setMessage('Computer audio is reaching Voice Bridge.');
        } else if (event.state === 'stopped' && capture) {
          void stopListening(false);
          setMessage(systemAudioCaptureError || 'Listening stopped.', Boolean(systemAudioCaptureError));
        }
      }
    } else if (event.type === 'warning' && capture) {
      setMessage(event.message || 'There was a problem processing speech.', true);
    }
  };
  socket.onclose = () => {
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connectSocket, 1800);
  };
}

const liveSessionIds = new Map();

// A "stopped" from an earlier session can arrive after a newer one has started.
function isStaleLiveStatus(event) {
  if (event.state === 'listening') liveSessionIds.set(event.source, event.session_id);
  else if (event.session_id) return event.session_id !== liveSessionIds.get(event.source);
  return false;
}

function recordLiveStatus(event) {
  if (!event.source || !event.state) return;
  liveSourceStates.set(event.source, event.state);
  const waiters = liveStatusWaiters.get(event.source) || [];
  const remaining = [];
  for (const waiter of waiters) {
    if (event.state === waiter.expectedState) {
      clearTimeout(waiter.timer);
      waiter.resolve();
    } else if (event.state === 'stopped') {
      clearTimeout(waiter.timer);
      waiter.reject(new Error(systemAudioCaptureError || 'Audio capture did not connect. Try again.'));
    } else {
      remaining.push(waiter);
    }
  }
  if (remaining.length) liveStatusWaiters.set(event.source, remaining);
  else liveStatusWaiters.delete(event.source);
}

function waitForLiveStatus(source, expectedState, timeoutMs = 12000) {
  if (source === 'system' && systemAudioCaptureError) {
    return Promise.reject(new Error(systemAudioCaptureError));
  }
  if (liveSourceStates.get(source) === expectedState) return Promise.resolve();
  if (liveSourceStates.get(source) === 'stopped') {
    return Promise.reject(new Error('Computer audio capture did not connect. Restart Voice Bridge and try again.'));
  }
  return new Promise((resolve, reject) => {
    const waiters = liveStatusWaiters.get(source) || [];
    const waiter = { expectedState, resolve, reject, timer: undefined };
    waiter.timer = setTimeout(() => {
      liveStatusWaiters.set(source, (liveStatusWaiters.get(source) || []).filter((item) => item !== waiter));
      reject(new Error('Computer audio capture did not connect. Restart Voice Bridge and try again.'));
    }, timeoutMs);
    waiters.push(waiter);
    liveStatusWaiters.set(source, waiters);
  });
}

function handleSystemAudioCaptureLog(event) {
  const detail = String(event?.payload || '').trim();
  if (!detail) return;
  const isError = detail.startsWith('CAPTURE_ERROR:');
  const message = detail.replace(/^CAPTURE_(?:ERROR|INFO):\s*/, '');
  if (isError) {
    systemAudioCaptureError = message;
    const waiters = liveStatusWaiters.get('system') || [];
    for (const waiter of waiters) {
      clearTimeout(waiter.timer);
      waiter.reject(new Error(message));
    }
    liveStatusWaiters.delete('system');
  } else {
    systemAudioCaptureInfo = message;
  }
  setMessage(message, isError);
  if (isError && capture?.source === 'system' && !capture.starting) void stopListening(false);
}

const tauriEventApi = window.__TAURI__?.event;
if (tauriEventApi?.listen) {
  tauriEventApi.listen('system-audio-capture-log', handleSystemAudioCaptureLog).catch(() => {});
}

function showEmptyTranscript() {
  const list = $('transcript-list');
  if (list.querySelector('.transcript-item')) return;
  const listening = Boolean(capture || serviceStatus?.live_audio_active);
  const text = listening ? 'Listening for speech' : 'Start listening to see speech and its translation here.';
  let empty = list.querySelector('.empty-state');
  if (empty?.dataset.text === text) return;
  empty = document.createElement('p');
  empty.className = 'empty-state';
  empty.dataset.text = text;
  empty.textContent = text;
  list.replaceChildren(empty);
}

function addTranscript(event) {
  const list = $('transcript-list');
  const id = event.transcript_id || `${Date.now()}`;
  const isPreview = event.type === 'transcript_partial' && event.preview === true;
  const isPartial = Boolean(event.partial || isPreview);
  let card = transcriptCards.get(id);
  const isNew = !card;
  if (isNew) {
    list.querySelector('.empty-state')?.remove();
    card = document.createElement('article');
    card.className = 'transcript-item';
    card.dataset.transcriptId = id;
    card.dataset.revision = '-1';
    card.innerHTML = '<div class="transcript-meta"><strong></strong><span></span></div><p class="transcript-source"></p><div class="translation-tools"><p class="transcript-translation"></p><button class="play-button" type="button" hidden>Play voice</button></div>';
    transcriptCards.set(id, card);
    // A phrase can finish before an earlier one appears, so place it by when it was spoken.
    card.startedAt = Number(event.started_at) || Date.now() / 1000;
    const older = [...list.children].find((item) => item.startedAt <= card.startedAt);
    list.insertBefore(card, older || null);
    const previewStatus = document.createElement('span');
    previewStatus.className = 'preview-status';
    card.querySelector('.transcript-meta').append(previewStatus);
  }
  if (card.dataset.final === 'true' || Number(event.revision || 0) < Number(card.dataset.revision)) return;
  card.querySelector('.transcript-meta strong').textContent = event.speaker || 'Live audio';
  const direction = event.source_language && event.target_language
    ? `${event.source_language.toUpperCase()} → ${event.target_language.toUpperCase()}`
    : '';
  card.querySelector('.transcript-meta span').textContent = [direction, event.mic_replaced && 'Virtual mic'].filter(Boolean).join(' · ');
  card.querySelector('.transcript-source').textContent = event.source || '';
  const previewStatus = card.querySelector('.preview-status');
  previewStatus.hidden = !isPreview;
  previewStatus.textContent = isPreview ? 'Checking…' : '';
  card.classList.toggle('is-preview', isPreview);
  const translated = card.querySelector('.transcript-translation');
  translated.textContent = event.translated || '';
  translated.hidden = !event.translated;
  card.classList.toggle('is-interim', isPartial);
  if (isPartial) card.dataset.revision = String(event.revision || 0);
  else card.dataset.final = 'true';

  if (!isPartial) {
    while (list.querySelectorAll('.transcript-item').length > 4) {
      const oldest = list.lastElementChild;
      transcriptCards.delete(oldest.dataset.transcriptId);
      oldest.remove();
    }
  }
}

const playing = new Set();

// The voice is generated after its caption, so it arrives as a separate event.
function addTranscriptAudio(event) {
  const card = transcriptCards.get(event.transcript_id);
  if (!card) return;
  if (event.mic_replaced) {
    const tag = card.querySelector('.transcript-meta span');
    tag.textContent = [tag.textContent, 'Virtual mic'].filter(Boolean).join(' · ');
  }
  if (!event.audio_wav_base64) return;
  const play = card.querySelector('.play-button');
  play.hidden = false;
  play.onclick = async () => {
    play.disabled = true;
    try {
      const audio = new Audio(`data:audio/wav;base64,${event.audio_wav_base64}`);
      playing.add(audio);
      audio.addEventListener('pause', () => { playing.delete(audio); play.disabled = false; }, { once: true });
      audio.addEventListener('ended', () => { play.disabled = false; }, { once: true });
      audio.addEventListener('error', () => { play.disabled = false; }, { once: true });
      await audio.play();
    } catch {
      play.disabled = false;
      setMessage('Could not play this translation.', true);
    }
  };
}
window.addEventListener('voice-stop-speech', () => {
  for (const audio of playing) audio.pause();
});

function discardTranscript(event) {
  const card = transcriptCards.get(event.transcript_id);
  if (!card || card.dataset.final === 'true') return;
  transcriptCards.delete(event.transcript_id);
  card.remove();
  const list = $('transcript-list');
  if (!list.querySelector('.transcript-item')) {
    showEmptyTranscript();
  }
}

function openLiveAudioSocket(source, direction, micOutputDevice = '') {
  const params = new URLSearchParams({ source, direction });
  if (micOutputDevice) params.set('mic_output_device', micOutputDevice);
  const liveSocket = new WebSocket(`${API.replace('http', 'ws')}/ws/live-audio?${params}`);
  liveSocket.binaryType = 'arraybuffer';
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Could not connect to speech processing.')), 5000);
    liveSocket.addEventListener('open', () => { clearTimeout(timeout); resolve(liveSocket); }, { once: true });
    liveSocket.addEventListener('error', () => { clearTimeout(timeout); reject(new Error('Could not connect to speech processing.')); }, { once: true });
    liveSocket.addEventListener('close', (event) => {
      clearTimeout(timeout);
      if (liveSocket !== capture?.socket) return;
      void stopListening(false);
      if (event.reason) setMessage(event.reason, true);
    });
  });
}

async function startListening() {
  const source = $('audio-source').value;
  const direction = $('translation-direction').value;
  const replaceMicrophone = source === 'microphone' && $('replace-microphone').checked && hasVoice() && serviceStatus?.speech_output !== false;
  const micOutputDevice = replaceMicrophone ? $('mic-output-device').value : '';
  if (replaceMicrophone && !micOutputDevice) {
    setMessage('Choose a virtual microphone first.', true);
    return;
  }
  if (['downloading', 'warming'].includes(serviceStatus?.model_setup?.state)) return;
  if (!modelsReady()) {
    await openMainWindow();
    return;
  }
  if (!invoke) {
    setMessage('Start Voice Bridge to use audio capture.', true);
    return;
  }

  captureTransition = true;
  liveSessionIds.delete(source);
  $('listen-button').disabled = true;
  $('listen-button').textContent = 'Starting…';
  setMessage(source === 'system' ? 'Starting computer audio capture…' : 'Starting microphone…');
  const pending = {};
  let micFellBack = false;
  try {
    if (source === 'system') {
      void refreshAudioOutput();
      systemAudioCaptureError = undefined;
      systemAudioCaptureInfo = undefined;
      liveSourceStates.delete('system');
      capture = { source, starting: true };
      await invoke('start_system_audio_capture', { direction });
      await waitForLiveStatus('system', 'listening');
      capture.starting = false;
      systemAudioSignalTimer = setTimeout(() => {
        if (capture?.source !== 'system' || capture.audioDetected) return;
        const message = capture.audioStream
          ? 'Audio is reaching Voice Bridge, but it is silent. Play audio and check the output volume.'
          : systemAudioCaptureInfo
            ? `No audio reached the speech service. Last capture step: ${systemAudioCaptureInfo}`
            : 'No computer audio is reaching Voice Bridge. Play audio in another app and check Screen & System Audio Recording permission.';
        setMessage(message, true);
      }, 4500);
    } else {
      const noiseSuppression = localStorage.getItem('mic-noise-reduction') !== 'false';
      const { stream, fellBack } = await window.VoiceAudio.getStream(noiseSuppression);
      micFellBack = fellBack;
      pending.stream = stream;
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass || !window.AudioWorkletNode) throw new Error('Microphone capture is unavailable.');
      const context = new AudioContextClass({ sampleRate: 48_000, latencyHint: 'interactive' });
      pending.context = context;
      await context.resume();
      await context.audioWorklet.addModule(new URL('./pcm-capture-worklet.js', document.baseURI).href);
      const liveSocket = await openLiveAudioSocket('microphone', direction, micOutputDevice);
      pending.socket = liveSocket;
      const input = context.createMediaStreamSource(stream);
      const captureNode = new AudioWorkletNode(context, 'voice-bridge-pcm-capture', {
        numberOfInputs: 1, numberOfOutputs: 0, channelCount: 2,
        channelCountMode: 'explicit', channelInterpretation: 'speakers',
      });
      captureNode.port.onmessage = (event) => {
        // The worklet also posts level objects, which only the main window displays.
        if (event.data instanceof ArrayBuffer && liveSocket.readyState === WebSocket.OPEN) {
          liveSocket.send(window.VoiceAudio.silence(event.data));
        }
      };
      input.connect(captureNode);
      capture = { source, stream, context, input, captureNode, socket: liveSocket, replaceMicrophone };
      Object.keys(pending).forEach((key) => { pending[key] = undefined; });
      window.VoiceAudio.attach(capture, { noiseSuppression, notify: setMessage, stop: () => stopListening(false) });
    }
    if (source === 'system') $('audio-output').hidden = false;
    setListening(source);
    $('listen-button').disabled = false;
    setMessage(source === 'system'
      ? 'Listening to computer audio.'
      : micFellBack
      ? 'Saved microphone unavailable. Using the default microphone.'
      : replaceMicrophone
        ? 'Listening. Translated voice is going to the virtual microphone.'
        : 'Listening to your microphone.');
    localStorage.setItem('direction', direction);
  } catch (error) {
    pending.socket?.close();
    pending.stream?.getTracks().forEach((track) => track.stop());
    if (pending.context && pending.context.state !== 'closed') {
      try { await pending.context.close(); } catch { /* Release a partially started microphone. */ }
    }
    if (capture) await stopListening(false);
    $('listen-button').disabled = false;
    await refreshStatus();
    setMessage(error?.name === 'NotAllowedError'
      ? 'Allow microphone access in macOS Settings.'
      : error?.message || 'Could not start listening.', true);
  } finally {
    captureTransition = false;
    updateAvailability();
  }
}

async function stopListening(showMessage = true) {
  const active = capture;
  if (!active) return;
  capture = undefined;
  window.VoiceAudio.detach();
  captureTransition = true;
  $('listen-button').disabled = true;
  $('listen-button').textContent = 'Stopping…';
  try {
    if (active.source === 'system') {
      await invoke?.('stop_system_audio_capture');
    } else {
      active.captureNode.disconnect();
      active.input.disconnect();
      active.stream.getTracks().forEach((track) => track.stop());
      if (active.socket?.readyState === WebSocket.OPEN) {
        await new Promise((resolve) => {
          const timeout = setTimeout(resolve, 1200);
          active.socket.addEventListener('message', (message) => {
            try {
              if (JSON.parse(message.data).state === 'flushed') {
                clearTimeout(timeout);
                resolve();
              }
            } catch { /* Ignore non-JSON data. */ }
          });
          active.socket.send('flush');
        });
      }
      active.socket.close();
      if (active.context.state !== 'closed') await active.context.close();
    }
  } catch (error) {
    setMessage(error?.message || 'Could not stop listening.', true);
  } finally {
    clearTimeout(systemAudioSignalTimer);
    systemAudioSignalTimer = undefined;
    setListening(undefined);
    captureTransition = false;
    updateAvailability();
    $('audio-output').hidden = true;
    if (showMessage) setMessage('Listening stopped.');
  }
}

async function refreshAudioOutput() {
  if (!invoke) return;
  try {
    const output = JSON.parse(await invoke('list_audio_outputs'));
    const active = output.outputs?.find((device) => device.id === output.current_output_id);
    $('audio-output-name').textContent = active?.name || 'No output found';
  } catch {
    $('audio-output-name').textContent = 'Unavailable';
  }
}

async function openMainWindow() {
  try { await invoke?.('open_main_window'); } catch { setMessage('Could not open Voice Bridge.', true); }
}

$('listen-button').addEventListener('click', () => {
  if (captureTransition || (serviceStatus?.live_audio_active && !capture)) return;
  if (capture) void stopListening();
  else void startListening();
});
$('open-main').addEventListener('click', () => { void openMainWindow(); });
$('clear-transcript').addEventListener('click', () => {
  transcriptCards.clear();
  $('transcript-list').replaceChildren();
  showEmptyTranscript();
});
$('close-panel').addEventListener('click', () => void invoke?.('hide_menu_window'));
$('quit-app').addEventListener('click', async () => {
  try { await invoke?.('quit_app'); } catch { setMessage('Could not quit Voice Bridge.', true); }
});
$('translation-direction').value = localStorage.getItem('direction') || 'both';
$('translation-direction').addEventListener('change', () => {
  localStorage.setItem('direction', $('translation-direction').value);
  updateAvailability();
});
$('audio-source').value = localStorage.getItem('live-audio-source') || 'microphone';
$('audio-source').addEventListener('change', () => {
  localStorage.setItem('live-audio-source', $('audio-source').value);
  updateMicReplacementControls();
  if ($('audio-source').value === 'system') void refreshAudioOutput();
});
$('replace-microphone').checked = localStorage.getItem('replace-microphone') === 'true';
$('replace-microphone').addEventListener('change', () => {
  localStorage.setItem('replace-microphone', String($('replace-microphone').checked));
  updateMicReplacementControls();
});
$('mic-output-device').addEventListener('change', () => {
  localStorage.setItem('mic-output-device', $('mic-output-device').value);
  updateMicReplacementControls();
});
$('refresh-virtual-microphones').addEventListener('click', () => void refreshVirtualMicrophones());

function updateMicReplacementControls() {
  const show = $('audio-source').value === 'microphone';
  const enabled = $('replace-microphone').checked;
  const voiceAvailable = hasVoice() && serviceStatus?.speech_output !== false;
  $('mic-replacement-controls').hidden = !show;
  $('virtual-mic-on').hidden = !show || !enabled || !voiceAvailable;
  $('mic-controls').hidden = !show;
  $('mic-output-device-row').hidden = !show || !enabled || !voiceAvailable;
  $('mic-replacement-note').hidden = !enabled;
  $('mic-replacement-note').textContent = serviceStatus?.speech_output === false
    ? 'Enable translated voice to use a virtual microphone.'
    : !hasVoice() ? 'Voice model missing. Open Models to restore voice output.'
    : enabled
    ? ($('mic-output-device').value
      ? 'Select this same device as the microphone in your call app.'
      : 'Install a virtual microphone such as BlackHole, then refresh.')
    : 'Optional. Your regular microphone stays unchanged until you turn this on.';
  $('mic-output-device').disabled = Boolean(capture || settingsPending) || serviceStatus?.speech_output === false || !enabled || !Boolean($('mic-output-device').value);
}

async function refreshVirtualMicrophones() {
  const select = $('mic-output-device');
  const saved = localStorage.getItem('mic-output-device') || '';
  select.disabled = true;
  select.replaceChildren(new Option('Checking virtual microphones…', ''));
  try {
    const response = await fetch(`${API}/api/audio/virtual-microphones`, { cache: 'no-store' });
    if (!response.ok) throw new Error('Could not list virtual microphones.');
    const result = await response.json();
    const devices = Array.isArray(result.devices) ? result.devices : [];
    select.replaceChildren();
    if (!devices.length) {
      select.append(new Option('No virtual microphone found', ''));
      return;
    }
    for (const device of devices) select.append(new Option(device.name, String(device.id)));
    if (devices.some((device) => String(device.id) === saved)) select.value = saved;
    else {
      select.selectedIndex = 0;
      localStorage.setItem('mic-output-device', select.value);
    }
  } catch {
    select.replaceChildren(new Option('Could not find virtual microphones', ''));
  } finally {
    updateMicReplacementControls();
  }
}

updateMicReplacementControls();
void refreshVirtualMicrophones();
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') void invoke?.('hide_menu_window');
});
applyThemePreference();
window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => {
  if ((localStorage.getItem('theme-preference') || 'system') === 'system') applyThemePreference();
});
window.addEventListener('storage', (event) => {
  if (event.key === 'theme-preference') applyThemePreference();
  if (event.key === 'direction' && !capture) {
    $('translation-direction').value = event.newValue || 'both';
    updateAvailability();
  }
  if (event.key === 'live-audio-source' && !capture) {
    $('audio-source').value = event.newValue === 'system' ? 'system' : 'microphone';
    updateMicReplacementControls();
    if ($('audio-source').value === 'system') void refreshAudioOutput();
  }
});

connectSocket();
void refreshStatus();
setInterval(() => { void refreshStatus(); }, 4000);

const { localize } = window.createLocalizer(
  '.transcript-source, .transcript-translation, [data-user-content="true"]',
);
function localizeMenu() {
  document.documentElement.lang = window.appLanguage();
  localize(document.body);
}
localizeMenu();
new MutationObserver(localizeMenu).observe(document.body, { subtree: true, childList: true, characterData: true });
window.addEventListener('storage', (event) => {
  if (event.key === 'app-language') localizeMenu();
});
