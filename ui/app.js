const API = 'http://127.0.0.1:8765';
const $ = (id) => document.getElementById(id);
let socket;
let phraseCount = 0;
let transcriptExportRecords = [];
const clearedTranscriptIds = new Set();
let lastMicrophoneMeterUpdate = 0;
let currentStatus;
const serviceStartedAt = Date.now();
const serviceStartupGraceMs = 180_000;
const colorScheme = window.matchMedia('(prefers-color-scheme: dark)');
const savedThemePreference = localStorage.getItem('theme-preference');
let themePreference = ['system', 'light', 'dark'].includes(savedThemePreference) ? savedThemePreference : 'system';

function applyCaptionPreferences() {
  const size = localStorage.getItem('caption-size') === 'large' ? 'large' : 'standard';
  const density = localStorage.getItem('caption-density') === 'compact' ? 'compact' : 'comfortable';
  document.documentElement.dataset.captionSize = size;
  document.documentElement.dataset.captionDensity = density;
  if ($('caption-size')) $('caption-size').value = size;
  if ($('caption-density')) $('caption-density').value = density;
  $('toggle-large-text')?.setAttribute('aria-pressed', String(size === 'large'));
}

applyCaptionPreferences();
window.addEventListener('storage', (event) => {
  if (event.key === 'caption-size' || event.key === 'caption-density') applyCaptionPreferences();
});

function applyTheme(preference) {
  const theme = preference === 'system' ? (colorScheme.matches ? 'dark' : 'light') : preference;
  document.documentElement.dataset.theme = theme;
  $('brand-logo').src = theme === 'dark' ? './assets/app-icon-dark.svg' : './assets/app-icon-light.svg';
  const toggle = $('theme-toggle');
  const nextTheme = theme === 'dark' ? 'light' : 'dark';
  const label = `Switch to ${nextTheme} mode`;
  toggle.setAttribute('aria-label', label);
  toggle.title = label;
  toggle.setAttribute('aria-pressed', String(theme === 'dark'));
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#101722' : '#edf1f2';
}

applyTheme(themePreference);
$('theme-toggle').addEventListener('click', () => {
  const nextTheme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  themePreference = nextTheme;
  localStorage.setItem('theme-preference', themePreference);
  applyTheme(themePreference);
});
colorScheme.addEventListener('change', () => {
  if (themePreference === 'system') applyTheme(themePreference);
});

let processorChangePending = false;
let advancedSettingsPending = false;
let statusRequest = 0;
let settingsRevision = 0;
let advancedSaveError = '';
let modelPreparationRequestInFlight = false;
let modelPreparationRequestFailed = false;

const { translate: localizeValue, localize: localizeNode } = window.createLocalizer(
  '.source-text, .translated-text, [data-user-content="true"]',
);

const languageSelects = document.querySelectorAll('.app-language');
function applyAppLanguage() {
  const language = window.appLanguage();
  document.documentElement.lang = language;
  localizeNode(document.body);
  for (const select of languageSelects) select.value = language;
  void window.__TAURI__?.core?.invoke('set_tray_labels', {
    show: localizeValue('Show listening controls'),
    open: localizeValue('Open Voice Bridge'),
    quit: localizeValue('Quit Voice Bridge'),
  }).catch(() => {});
}

applyAppLanguage();
const languageObserver = new MutationObserver((mutations) => {
  for (const mutation of mutations) {
    if (mutation.type === 'characterData') localizeNode(mutation.target);
    else if (mutation.type === 'attributes') localizeNode(mutation.target);
    else for (const node of mutation.addedNodes) localizeNode(node);
  }
});
languageObserver.observe(document.body, {
  subtree: true,
  childList: true,
  characterData: true,
  attributes: true,
  attributeFilter: ['placeholder', 'title', 'aria-label', 'aria-valuetext'],
});
for (const select of languageSelects) {
  select.addEventListener('change', () => {
    localStorage.setItem('app-language', select.value);
    applyAppLanguage();
  });
}

let showOriginalSpeech = localStorage.getItem('show-original-speech') !== 'false';
$('show-source').checked = showOriginalSpeech;
function applyOriginalSpeechVisibility(visible) {
  showOriginalSpeech = visible;
  localStorage.setItem('show-original-speech', String(visible));
  $('toggle-source').setAttribute('aria-pressed', String(visible));
  for (const source of document.querySelectorAll('.source-text')) {
    source.hidden = !visible && source.closest('.transcript-item')?.dataset.hasTranslation === 'true';
  }
}
applyOriginalSpeechVisibility(showOriginalSpeech);
$('show-source').addEventListener('change', () => applyOriginalSpeechVisibility($('show-source').checked));

// Captions read top to bottom, oldest first. The list follows new phrases only
// while the reader is already at the bottom.
const transcriptList = $('transcript-list');
const maxTranscriptItems = 500;
const maxReplayableItems = 30; // Translated audio is large, so only recent phrases keep it.
let followLatest = true;
let savedTranscriptScroll = 0;
let unreadPhrases = 0;

function updateJumpButton() {
  if (followLatest) unreadPhrases = 0;
  $('jump-latest').hidden = followLatest;
  $('jump-count').hidden = !unreadPhrases;
  $('jump-count').textContent = unreadPhrases || '';
}

function pinTranscript() {
  if (transcriptList.clientHeight && transcriptList.scrollHeight <= transcriptList.clientHeight + 1) followLatest = true;
  if (followLatest) transcriptList.scrollTop = transcriptList.scrollHeight;
  updateJumpButton();
}

transcriptList.addEventListener('scroll', () => {
  if (!transcriptList.clientHeight) return;
  const top = transcriptList.scrollTop;
  const gap = transcriptList.scrollHeight - top - transcriptList.clientHeight;
  // Any upward move releases the list, or incoming partial text would pull a slow scroll back down.
  followLatest = gap < (top < savedTranscriptScroll ? 2 : 40);
  savedTranscriptScroll = top;
  updateJumpButton();
});
// Also restores the reading position when the Voice tab is shown again.
new ResizeObserver(() => {
  if (!transcriptList.clientHeight) return;
  if (!followLatest) transcriptList.scrollTop = savedTranscriptScroll;
  pinTranscript();
}).observe(transcriptList);
$('jump-latest').addEventListener('click', () => {
  followLatest = true;
  pinTranscript();
});
$('toggle-source').addEventListener('click', () => {
  $('show-source').checked = !showOriginalSpeech;
  applyOriginalSpeechVisibility($('show-source').checked);
  pinTranscript();
});
$('toggle-large-text').addEventListener('click', () => {
  const large = document.documentElement.dataset.captionSize !== 'large';
  localStorage.setItem('caption-size', large ? 'large' : 'standard');
  applyCaptionPreferences();
  pinTranscript();
});

function markTranscriptItems() {
  const items = [...transcriptList.querySelectorAll('.transcript-item')];
  const last = items.at(-1);
  items.forEach((item, index) => {
    item.classList.toggle('same-source', index > 0 && items[index - 1].dataset.origin === item.dataset.origin);
    // The newest translation stays large while the next phrase is still being translated.
    item.classList.toggle('is-current', item === last
      || (item === items.at(-2) && last.dataset.hasTranslation === 'false'));
  });
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement('textarea');
    area.value = text;
    document.body.append(area);
    area.select();
    const copied = document.execCommand('copy');
    area.remove();
    return copied;
  }
}

function setTopStatus(label, state = 'starting', detail = label) {
  $('top-status').textContent = label;
  $('top-status').title = detail;
  $('top-dot').title = detail;
  $('top-dot').classList.toggle('online', state === 'online');
  $('top-dot').classList.toggle('error', state === 'error');
  $('top-dot').classList.toggle('starting', state === 'starting');
}

function setMessage(message, isError = false, id = 'live-audio-message') {
  const el = $(id);
  el.textContent = message || '';
  el.classList.toggle('error', isError);
  if (id === 'live-audio-message') el.hidden = !message;
}

function updateMicrophoneMeter(level = 0, force = false) {
  const now = performance.now();
  if (!force && now - lastMicrophoneMeterUpdate < 90) return;
  lastMicrophoneMeterUpdate = now;
  const rms = Math.max(0, Number(level) || 0);
  const decibels = rms > 0 ? 20 * Math.log10(rms) : -60;
  const percent = Math.max(0, Math.min(100, Math.round(((decibels + 60) / 60) * 100)));
  const meter = $('microphone-meter');
  meter.setAttribute('aria-valuenow', String(percent));
  meter.setAttribute('aria-valuetext', rms >= 0.006
    ? `Input detected, ${percent}%` : 'No input detected');
  $('microphone-meter-fill').style.width = `${percent}%`;
  $('transcript-list').style.setProperty('--level', String(percent / 100));
  $('microphone-meter-value').textContent = `${percent}%`;
}

function refreshReplayAvailability(status) {
  document.querySelectorAll('.replay-button').forEach((button) => {
    if (button.dataset.localAudio === 'true') setLocalReplayButton(button.closest('.transcript-item'));
    else button.hidden = true;
  });
}

function currentDirection() {
  return $('direction')?.value || localStorage.getItem('direction') || 'both';
}

function isModelsReady(status = currentStatus, direction = currentDirection()) {
  if (!status) return false;
  if (Array.isArray(status.ready_directions)) return status.ready_directions.includes(direction);
  const models = status.models || {};
  const present = (value) => Boolean(value && value !== 'download required' && value !== 'model files missing');
  if (!present(models.stt)) return false;
  if (direction === 'en-ru') return present(models.streaming_stt) && models.translation_en_ru === 'ready' && present(models.tts_ru);
  if (direction === 'ru-en') return present(models.russian_streaming_stt) && models.translation_ru_en === 'ready' && present(models.tts);
  return present(models.streaming_stt) && models.translation_en_zh === 'ready'
    && models.translation_zh_en === 'ready' && present(models.tts);
}

function directionHasVoice(status, direction) {
  const value = status?.models?.[direction === 'en-ru' ? 'tts_ru' : 'tts'];
  return Boolean(value && value !== 'model files missing' && value !== 'download required');
}

function renderProcessorSettings(status, updateMessage = true) {
  const select = $('model-device');
  const models = status.models || {};
  const setup = status.model_setup || {};
  const available = new Set(models.available_devices || ['cpu']);
  const requested = ['auto', 'cpu', 'mps', 'cuda'].includes(models.requested_device)
    ? models.requested_device
    : 'auto';
  for (const option of select.options) {
    const supported = option.value === 'auto' || available.has(option.value);
    option.disabled = !supported;
    option.title = supported ? '' : `${option.value.toUpperCase()} is not available on this device`;
  }
  if (!processorChangePending && document.activeElement !== select) select.value = requested;
  const preparing = ['downloading', 'warming'].includes(setup.state);
  const listening = Boolean(status.live_audio_active);
  select.disabled = processorChangePending || advancedSettingsPending || listening || preparing;
  if (!updateMessage) return;
  const streamingProvider = String(models.streaming_stt_provider || '');
  const streamingFallback = streamingProvider.includes('fallback from');
  let message = 'Choose a processor, then prepare speech before listening.';
  if (listening) message = 'Stop listening to change.';
  else if (preparing) message = 'Wait for setup to finish.';
  else if (streamingFallback) {
    message = 'Live recognition is using CPU because the selected device is unavailable for speech.';
  } else if (requested !== 'auto' && !available.has(requested)) {
    message = 'Not available on this device.';
  }
  $('device-message').textContent = message;
  $('device-message').hidden = false;
}

function renderPipelineMetrics(metrics = {}) {
  const stages = metrics.stages || {};
  for (const [stage, id] of [
    ['quick_recognition', 'metric-quick-recognition'],
    ['recognition', 'metric-recognition'],
    ['streaming_recognition', 'metric-streaming-recognition'],
    ['translation', 'metric-translation'],
    ['caption', 'metric-caption'],
    ['speech_generation', 'metric-speech-generation'],
    ['playback', 'metric-playback'],
  ]) {
    const summary = stages[stage];
    $(id).textContent = summary?.samples
      ? `${summary.average_ms} ms avg · ${summary.last_ms} ms last`
      : '—';
  }
  const queueWait = metrics.queue_wait;
  $('metric-queue-wait').textContent = queueWait?.samples
    ? `${queueWait.p95_ms} ms`
    : '—';
  $('metric-dropped-phrases').textContent = String(metrics.counters?.dropped_phrases || 0);
}

function renderVoiceOptions(status) {
  const disabled = advancedSettingsPending || processorChangePending || Boolean(
    status.live_audio_active || liveAudioCapture || captureTransition ||
    ['downloading', 'warming'].includes(status.model_setup?.state)
  );
  for (const [id, key] of [['whisper-refinement', 'whisper_refinement'], ['speech-output', 'speech_output']]) {
    const input = $(id);
    if (!advancedSettingsPending) input.checked = status[key] !== false;
    input.disabled = disabled;
  }
  const whisperMissing = status.whisper_refinement !== false && status.models?.stt === 'download required';
  const voiceMissing = status.speech_output !== false && !directionHasVoice(status, currentDirection());
  $('optional-model-note').hidden = !whisperMissing && !voiceMissing;
  $('optional-model-copy').textContent = 'An optional model is missing. Captions can still run.';
}

function renderAdvancedSettings(status, updateMessage = true, force = false) {
  renderVoiceOptions(status);
  const models = status.models || {};
  const setup = status.model_setup || {};
  const controls = [
    ['cpu-threads', 'cpu-threads-value', models.cpu_threads || 4],
    ['recognition-beam', 'recognition-beam-value', models.whisper_beam_size || 2],
    ['translation-beam', 'translation-beam-value', models.translation_beam_size || 2],
    ['speech-pause', 'speech-pause-value', status.vad_silence_ms || 500],
  ];
  const cpuThreadLimit = Math.max(
    Number(models.cpu_thread_limit || 16),
    Number(models.cpu_threads || 4),
  );
  $('cpu-threads').max = String(cpuThreadLimit);
  for (const [inputId, outputId, value] of controls) {
    const input = $(inputId);
    if (!advancedSettingsPending && document.activeElement !== input) input.value = String(value);
    $(outputId).textContent = inputId === 'speech-pause'
      ? `${(Number(input.value) / 1000).toFixed(2).replace(/0$/, '')} s`
      : input.value;
  }
  const recognitionBeam = Number(models.whisper_beam_size || 2);
  const translationBeam = Number(models.translation_beam_size || 2);
  const silenceMs = Number(status.vad_silence_ms || 500);
  const responseStyle = recognitionBeam === 1 && translationBeam === 1 && silenceMs === 350
    ? 'quick'
    : recognitionBeam === 4 && translationBeam === 3 && silenceMs === 750
      ? 'accurate'
      : recognitionBeam === 2 && translationBeam === 2 && silenceMs === 500
        ? 'balanced'
        : 'custom';
  if (!advancedSettingsPending && (force || document.activeElement !== $('response-style'))) {
    $('response-style').value = responseStyle;
  }
  if (!advancedSettingsPending && document.activeElement !== $('speech-detection')) {
    $('speech-detection').value = String(status.vad_mode ?? 2);
  }
  const preparing = ['downloading', 'warming'].includes(setup.state);
  const listening = Boolean(status.live_audio_active);
  const disabled = advancedSettingsPending || processorChangePending || listening || preparing;
  for (const [inputId] of controls) $(inputId).disabled = disabled;
  $('response-style').disabled = disabled;
  $('speech-detection').disabled = disabled;
  if (!updateMessage) return;
  $('advanced-settings-note').textContent = advancedSaveError || (listening
    ? 'Stop listening to change.'
    : preparing
      ? 'Wait for setup to finish.'
      : 'Changes apply next time you start listening.');
}

function renderSettings(status) {
  renderProcessorSettings(status);
  renderAdvancedSettings(status);
  updateModelSetupActions(status);
}

function updateModelSetupActions(status) {
  const setup = status?.model_setup || {};
  const ready = isModelsReady(status);
  const fullyPrepared = Boolean(status?.prepared_directions?.includes(currentDirection()));
  const busy = ['downloading', 'warming'].includes(setup.state);
  // A failed single download is retried from its own row, not from here.
  const setupFailed = setup.state === 'error' && setup.stage !== 'download';
  const button = $('prepare-models');
  button.hidden = fullyPrepared && !busy && !setupFailed && !modelPreparationRequestFailed;
  button.disabled = !status || busy || Boolean(status?.live_audio_active || liveAudioCapture || captureTransition) || modelPreparationRequestInFlight;
  button.textContent = busy || modelPreparationRequestInFlight ? 'Preparing…'
    : setupFailed || modelPreparationRequestFailed ? 'Try again' : 'Prepare models';
  $('first-run-banner').hidden = ready;
  $('banner-title').textContent = busy ? 'Preparing models' : 'Models needed';
  $('banner-copy').textContent = busy ? setup.message || 'Preparing models for this direction…'
    : 'Open Models to prepare this translation direction.';
  const messages = $('model-message');
  messages.textContent = modelPreparationRequestFailed
    ? 'Could not start setup. Check your connection and try again.'
    : busy ? '' : setup.state === 'error' ? setup.message || '' : fullyPrepared ? 'Models for this direction are ready.' : ready ? 'Captions are ready. Prepare models for your selected options.' : 'Prepare the required models before listening.';
  messages.classList.toggle('error', setup.state === 'error' || modelPreparationRequestFailed);
  messages.title = setup.error_detail || '';
  const total = Math.max(1, Number(setup.total || 6));
  const completed = Math.min(total, Number(setup.completed || 0));
  const track = $('model-progress-track');
  const stageShare = setup.stage_total_bytes ? Math.min(1, setup.stage_bytes / setup.stage_total_bytes) : 0;
  track.parentElement.hidden = !busy;
  track.setAttribute('aria-valuemax', String(total));
  track.setAttribute('aria-valuenow', String(completed));
  $('model-progress').style.width = `${Math.min(1, (completed + stageShare) / total) * 100}%`;
  $('model-progress-label').textContent = setup.message || 'Preparing…';
  $('model-direction').value = currentDirection();
}

function renderStatus(status) {
  const previousBusy = ['downloading', 'warming'].includes(currentStatus?.model_setup?.state);
  const previousCompleted = currentStatus?.model_setup?.completed;
  currentStatus = status;
  const listening = Boolean(status.live_audio_active || liveAudioCapture);
  const busy = ['downloading', 'warming'].includes(status.model_setup?.state);
  const ready = isModelsReady(status);
  const failed = status.model_setup?.state === 'error';
  if (listening) setTopStatus('Listening', 'online');
  else if (busy) setTopStatus('Preparing models', 'starting');
  else if (ready) setTopStatus(status.speech_output !== false && directionHasVoice(status, currentDirection()) ? 'Ready' : 'Captions only', 'online');
  else setTopStatus(failed ? 'Setup needs attention' : 'Setup needed', failed ? 'error' : 'starting');
  const source = liveAudioCapture?.source || status.active_audio_sources?.[0];
  $('stream-status').textContent = listening
    ? source === 'system' ? 'Listening to computer audio' : 'Listening to your microphone'
    : 'Not listening';
  $('listen-pulse').classList.toggle('active', listening);
  if (!$('transcript-list').querySelector('.transcript-item')) showEmptyTranscript();
  const externalListening = Boolean(status.live_audio_active && !liveAudioCapture && !captureTransition);
  $('direction').disabled = listening || captureTransition;
  $('live-source-select').disabled = listening || captureTransition;
  $('live-listen-button').disabled = captureTransition || advancedSettingsPending || externalListening || (!listening && (!ready || busy));
  if (!captureTransition) {
    $('live-listen-button').textContent = externalListening ? 'Listening in quick controls'
      : liveAudioCapture ? 'Stop listening' : 'Start listening';
  }
  $('model-direction').disabled = listening || busy || modelPreparationRequestInFlight;
  if (!ready || busy) $('live-listen-button').title = 'Prepare models for this direction.';
  else $('live-listen-button').removeAttribute('title');
  const voiceAvailable = status.speech_output !== false && directionHasVoice(status, currentDirection());
  $('replace-microphone').disabled = listening || captureTransition || !voiceAvailable;
  $('mic-replacement-controls').hidden = $('live-source-select').value === 'system';
  $('mic-output-device-row').hidden = !voiceAvailable || !$('replace-microphone').checked;
  $('mic-replacement-note').hidden = voiceAvailable && !$('replace-microphone').checked;
  $('mic-replacement-note').textContent = status.speech_output === false
    ? 'Enable translated voice to use a virtual microphone.'
    : !voiceAvailable
    ? 'Voice model missing. Open Models to enable virtual microphone output.'
    : $('replace-microphone').checked
      ? ($('mic-output-device').value ? 'Select this same device as the microphone in your call app.' : 'Install a virtual microphone such as BlackHole, then refresh.')
      : 'Optional. Your regular microphone stays unchanged until you turn this on.';
  renderPipelineMetrics(status.models?.pipeline_metrics || {});
  renderSettings(status);
  const signature = JSON.stringify([busy, listening, status.model_setup?.stage, status.model_setup?.stage_bytes, status.model_setup?.downloads]);
  if (libraryModels.length && signature !== modelLibrarySignature) renderModelLibrary(libraryModels);
  modelLibrarySignature = signature;
  if (previousBusy && (!busy || previousCompleted !== status.model_setup?.completed)) void refreshModelLibrary();
}

async function refreshStatus() {
  const request = ++statusRequest;
  const revision = settingsRevision;
  try {
    const response = await fetch(`${API}/api/status`, { cache: 'no-store' });
    if (!response.ok) throw new Error('Local service is not responding');
    const status = await response.json();
    if (request === statusRequest && revision === settingsRevision) renderStatus(status);
  } catch {
    if (request !== statusRequest || revision !== settingsRevision) return;
    if (!liveAudioCapture && !captureTransition) {
      $('live-listen-button').disabled = true;
      $('prepare-models').disabled = true;
    }
    const elapsed = Date.now() - serviceStartedAt;
  if (elapsed < serviceStartupGraceMs) setTopStatus('Starting voice service', 'starting', 'The app starts this service automatically.');
    else setTopStatus('Service offline', 'error', 'The local voice service is not responding. Try restarting the app.');
  }
}

async function requestModelPreparation(direction = currentDirection()) {
  if (modelPreparationRequestInFlight) return;
  modelPreparationRequestInFlight = true;
  modelPreparationRequestFailed = false;
  updateModelSetupActions(currentStatus);
  try {
    const response = await fetch(`${API}/api/models/prepare`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ direction }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Could not prepare speech models.');
    if (currentStatus && result.model_setup) renderStatus({ ...currentStatus, model_setup: result.model_setup });
    await refreshStatus();
  } catch (error) {
    modelPreparationRequestFailed = true;
    const message = error instanceof TypeError
      ? 'Could not start speech downloads. Check your internet connection and try again.'
      : error.message || 'Could not start speech downloads. Check your internet connection and try again.';
    if (currentStatus) renderSettings(currentStatus);
    updateModelSetupActions(currentStatus);
    setMessage(message, true, 'model-message');
  } finally {
    modelPreparationRequestInFlight = false;
    if (currentStatus) renderSettings(currentStatus);
    else updateModelSetupActions(currentStatus);

  }
}

function showEmptyTranscript() {
  const list = $('transcript-list');
  const listening = Boolean(liveAudioCapture || currentStatus?.live_audio_active);
  let empty = list.querySelector('.empty-state');
  if (empty?.dataset.listening === String(listening)) return;
  if (!empty) {
    empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.innerHTML = '<div class="empty-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div><strong></strong><span></span>';
    list.replaceChildren(empty);
  }
  empty.dataset.listening = String(listening);
  empty.classList.toggle('is-listening', listening);
  empty.querySelector('strong').textContent = listening ? 'Listening for speech' : 'No speech yet';
  empty.querySelector('span').textContent = listening
    ? 'Captions appear here as people speak.'
    : 'Start listening to see speech and its translation here.';
}

function addTranscript(event) {
  const list = $('transcript-list');
  let card = event.transcript_id
    ? [...list.querySelectorAll('.transcript-item')].find((item) => item.dataset.transcriptId === event.transcript_id)
    : null;
  const isPreview = event.type === 'transcript_partial' && event.preview === true;
  const isPartial = Boolean(event.partial || isPreview);
  if (card?.dataset.final === 'true' || (card && Number(event.revision || 0) < Number(card.dataset.revision || 0))) return card;
  const isNew = !card;
  if (event.transcript_id && clearedTranscriptIds.has(event.transcript_id)) return;
  if (isNew) {
    list.querySelector('.empty-state')?.remove();
    card = document.createElement('article');
    card.className = 'transcript-item';
    card.dataset.transcriptId = event.transcript_id || '';
    card.innerHTML = '<div class="transcript-head"><span class="speaker-name"></span><span class="language-tag"></span><time class="spoken-time"></time><button class="copy-button" type="button" aria-label="Copy this phrase">Copy</button></div><div class="transcript-text source-text"></div><div class="translation-row"><div class="transcript-text translated-text"></div><button class="replay-button" type="button" aria-label="Play translated speech on this device"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 8v4h3l4 3V5L6 8H3Z"/><path d="m13 7 5 3-5 3z"/></svg><span>Play voice</span></button></div>';
    // A phrase can finish before an earlier one appears, so place it by when it was spoken.
    card.startedAt = Number(event.started_at) || Date.now() / 1000;
    const newer = [...list.children].find((item) => item.startedAt > card.startedAt);
    list.insertBefore(card, newer || null);
    const spoken = new Date(card.startedAt * 1000);
    card.querySelector('.spoken-time').dateTime = spoken.toISOString();
    card.querySelector('.spoken-time').textContent = spoken.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const previewStatus = document.createElement('span');
    previewStatus.className = 'preview-status';
    card.querySelector('.spoken-time').before(previewStatus);
  }
  const direction = event.source_language && event.target_language
    ? `${event.source_language.toUpperCase()} → ${event.target_language.toUpperCase()}`
    : '';
  card.querySelector('.speaker-name').textContent = event.speaker || 'Audio source';
  const tag = [direction, event.mic_replaced && 'Virtual mic'].filter(Boolean).join(' · ');
  card.querySelector('.language-tag').textContent = tag;
  card.dataset.origin = `${event.speaker || ''}|${tag}`;
  card.querySelector('.source-text').textContent = event.source || '';
  const previewStatus = card.querySelector('.preview-status');
  previewStatus.hidden = !isPreview;
  previewStatus.textContent = isPreview ? 'Checking…' : '';
  card.classList.toggle('is-preview', isPreview);
  const isLiveTranscript = String(event.speaker_id || '').startsWith('live-');
  card.dataset.liveTranscript = String(isLiveTranscript);
  card.classList.toggle('is-live-transcript', isLiveTranscript);
  card.dataset.hasTranslation = String(Boolean(event.translated));
  card.querySelector('.source-text').hidden = !showOriginalSpeech && Boolean(event.translated);
  const hasTranslation = Boolean(event.translated);
  card.querySelector('.translated-text').textContent = event.translated || (isPartial && event.target_language ? 'Translating…' : 'No translation for this language');
  if (!hasTranslation && (isLiveTranscript || !isPartial || !event.target_language)) {
    card.querySelector('.translated-text').hidden = true;
    card.querySelector('.translation-row').hidden = true;
  } else {
    card.querySelector('.translated-text').hidden = false;
    card.querySelector('.translation-row').hidden = false;
  }
  card.classList.toggle('is-interim', isPartial);
  if (isPartial) card.dataset.revision = String(event.revision || 0);
  else card.dataset.final = 'true';
  const replayButton = card.querySelector('.replay-button');
  replayButton.hidden = !card.localAudioWav;
  if (isLiveTranscript) card.querySelector('.translation-row').hidden = !hasTranslation && replayButton.hidden;
  $('clear-button').disabled = false;
  // Trimming from the top would move the text under someone reading back.
  while (followLatest && list.querySelectorAll('.transcript-item').length > maxTranscriptItems) {
    if (activeLocalPlaybackCard === list.firstElementChild) stopLocalAudio(activeLocalPlaybackCard);
    list.firstElementChild.remove();
  }
  setLocalReplayButton(card);
  if (!isPartial && card.dataset.counted !== 'true') {
    card.dataset.counted = 'true';
    phraseCount += 1;
    if (!followLatest) unreadPhrases += 1;
    $('phrase-count').textContent = `${phraseCount} ${phraseCount === 1 ? 'phrase' : 'phrases'}`;
  }
  if (!isPartial && card.dataset.exported !== 'true') {
    card.dataset.exported = 'true';
    transcriptExportRecords.push({
      startedAt: card.startedAt,
      timestamp: new Date(card.startedAt * 1000).toLocaleTimeString(),
      speaker: event.speaker || 'Audio source',
      source: event.source || '',
      translated: event.translated || '',
      sourceLanguage: event.source_language || '',
      targetLanguage: event.target_language || '',
    });
    if (transcriptExportRecords.length > 2000) transcriptExportRecords.shift();
    $('export-captions').disabled = false;
    $('copy-captions').disabled = false;
    $('clear-button').disabled = false;
  }
  markTranscriptItems();
  pinTranscript();
  return card;
}

// The voice is generated after its caption, so it arrives as a separate event.
function addTranscriptAudio(event) {
  const card = [...transcriptList.querySelectorAll('.transcript-item')]
    .find((item) => item.dataset.transcriptId === event.transcript_id);
  if (!card) return;
  if (event.mic_replaced) {
    const tag = card.querySelector('.language-tag');
    tag.textContent = [tag.textContent, 'Virtual mic'].filter(Boolean).join(' · ');
    card.dataset.origin += ' · Virtual mic';
    markTranscriptItems();
  }
  if (!event.audio_wav_base64) return;
  card.localAudioWav = event.audio_wav_base64;
  const button = card.querySelector('.replay-button');
  button.dataset.localAudio = 'true';
  button.hidden = false;
  card.querySelector('.translation-row').hidden = false;
  setLocalReplayButton(card);
  const replayable = [...transcriptList.querySelectorAll('.transcript-item')].filter((item) => item.localAudioWav);
  for (const old of replayable.slice(0, -maxReplayableItems)) {
    if (activeLocalPlaybackCard === old) continue;
    old.localAudioWav = undefined;
    delete old.querySelector('.replay-button').dataset.localAudio;
    old.querySelector('.replay-button').hidden = true;
  }
  pinTranscript();
}

function discardTranscript(event) {
  const list = $('transcript-list');
  const card = [...list.querySelectorAll('.transcript-item')]
    .find((item) => item.dataset.transcriptId === event.transcript_id);
  if (!card || card.dataset.final === 'true') return;
  if (activeLocalPlaybackCard === card) stopLocalAudio(card);
  card.remove();
  markTranscriptItems();
  pinTranscript();
  if (!list.querySelector('.transcript-item')) {
    showEmptyTranscript();
    $('clear-button').disabled = transcriptExportRecords.length === 0;
  }
}

function setLocalReplayButton(card, state) {
  const button = card?.querySelector('.replay-button');
  if (!button || button.dataset.localAudio !== 'true') return;
  const playbackState = state || (card.localAudioLoading ? 'loading' : card.localAudioSource ? 'playing' : 'idle');
  const label = button.querySelector('span');
  button.disabled = playbackState === 'loading';
  button.dataset.playbackState = playbackState;
  button.setAttribute('aria-pressed', String(playbackState === 'playing'));
  if (playbackState === 'loading') {
    label.textContent = 'Starting…';
    button.setAttribute('aria-label', 'Starting translated speech playback');
  } else if (playbackState === 'playing') {
    label.textContent = 'Stop voice';
    button.setAttribute('aria-label', 'Stop translated speech on this device');
    button.title = 'Stop translated speech on this device';
  } else {
    label.textContent = 'Play voice';
    button.setAttribute('aria-label', 'Play translated speech on this device');
    button.title = 'Play this translation on this device';
  }
}

function stopLocalAudio(card) {
  const source = card?.localAudioSource;
  if (!source) return false;
  card.localAudioSource = undefined;
  if (activeLocalPlaybackCard === card) activeLocalPlaybackCard = undefined;
  try { source.stop(); } catch { /* Playback may have ended between the click and stop. */ }
  setLocalReplayButton(card, 'idle');
  return true;
}

async function playLocalAudio(card) {
  if (!card?.localAudioWav) throw new Error('No translated audio is available.');
  if (card.localAudioSource) return;
  if (activeLocalPlaybackCard && activeLocalPlaybackCard !== card) stopLocalAudio(activeLocalPlaybackCard);
  card.localAudioLoading = true;
  setLocalReplayButton(card, 'loading');
  let source;
  const stopsBefore = speechStopCount;
  try {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error('Audio playback is unavailable.');
    if (!localPlaybackContext || localPlaybackContext.state === 'closed') {
      localPlaybackContext = new AudioContextClass({ latencyHint: 'interactive' });
    }
    if (localPlaybackContext.state === 'suspended') await localPlaybackContext.resume();
    const binary = atob(card.localAudioWav);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    const audio = await localPlaybackContext.decodeAudioData(bytes.buffer);
    if (stopsBefore !== speechStopCount) return;
    source = localPlaybackContext.createBufferSource();
    source.buffer = audio;
    source.connect(localPlaybackContext.destination);
    card.localAudioSource = source;
    activeLocalPlaybackCard = card;
    card.localAudioLoading = false;
    setLocalReplayButton(card, 'playing');
    await new Promise((resolve) => {
      source.addEventListener('ended', () => {
        if (card.localPlaybackStartedAt) {
          void fetch(`${API}/api/metrics/playback`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ elapsed_ms: Math.max(0, performance.now() - card.localPlaybackStartedAt) }),
          }).catch(() => {});
          card.localPlaybackStartedAt = undefined;
        }
        if (card.localAudioSource === source) {
          card.localAudioSource = undefined;
          if (activeLocalPlaybackCard === card) activeLocalPlaybackCard = undefined;
          setLocalReplayButton(card, 'idle');
        }
        resolve();
      }, { once: true });
      card.localPlaybackStartedAt = performance.now();
      source.start();
      setMessage('Playing translated speech on this device.', false, 'live-audio-message');
    });
  } finally {
    card.localAudioLoading = false;
    if (source && card.localAudioSource === source) stopLocalAudio(card);
    else if (!card.localAudioSource) setLocalReplayButton(card, 'idle');
  }
}

let localPlaybackContext;
let activeLocalPlaybackCard;
let speechStopCount = 0;

window.addEventListener('voice-stop-speech', () => {
  speechStopCount += 1;  // Also cancels a phrase that is still being decoded.
  if (activeLocalPlaybackCard) stopLocalAudio(activeLocalPlaybackCard);
});

let liveAudioCapture;
let captureTransition = false;
let systemAudioSignalTimer;
let systemAudioCaptureError;
let systemAudioCaptureInfo;
const liveSourceStates = new Map();
const liveStatusWaiters = new Map();

const liveSessionIds = new Map();

// A "stopped" from an earlier session can arrive after a newer one has started.
function isStaleLiveStatus(event) {
  if (event.state === 'listening') liveSessionIds.set(event.source, event.session_id);
  else if (event.session_id) return event.session_id !== liveSessionIds.get(event.source);
  return false;
}

function waitForLiveStatus(source, expectedState, timeoutMs = 12000) {
  if (source === 'system' && systemAudioCaptureError) {
    return Promise.reject(new Error(systemAudioCaptureError));
  }
  if (liveSourceStates.get(source) === expectedState) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const waiters = liveStatusWaiters.get(source) || [];
    const waiter = { expectedState, resolve, reject, timer: undefined };
    waiter.timer = window.setTimeout(() => {
      const current = liveStatusWaiters.get(source) || [];
      liveStatusWaiters.set(source, current.filter((item) => item !== waiter));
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
      window.clearTimeout(waiter.timer);
      waiter.reject(new Error(message));
    }
    liveStatusWaiters.delete('system');
  } else {
    systemAudioCaptureInfo = message;
  }
  setMessage(message, isError, 'live-audio-message');
  if (isError && liveAudioCapture?.source === 'system' && !liveAudioCapture.starting) {
    void stopLiveTranslation(false);
  }
}

const tauriEventApi = window.__TAURI__?.event;
if (tauriEventApi?.listen) {
  tauriEventApi.listen('system-audio-capture-log', handleSystemAudioCaptureLog).catch(() => {});
}

function recordLiveStatus(event) {
  if (!event.source || !event.state) return;
  liveSourceStates.set(event.source, event.state);
  const waiters = liveStatusWaiters.get(event.source) || [];
  const remaining = [];
  for (const waiter of waiters) {
    if (event.state === waiter.expectedState) {
      window.clearTimeout(waiter.timer);
      waiter.resolve();
    } else if (event.state === 'stopped') {
      window.clearTimeout(waiter.timer);
      waiter.reject(new Error(systemAudioCaptureError || 'Computer audio capture did not connect. Restart Voice Bridge and try again.'));
    } else {
      remaining.push(waiter);
    }
  }
  if (remaining.length) liveStatusWaiters.set(event.source, remaining);
  else liveStatusWaiters.delete(event.source);

  if (event.source !== 'system' || liveAudioCapture?.source !== 'system') return;
  if (event.state === 'audio_stream') liveAudioCapture.audioStream = true;
  if (event.state === 'audio_detected') {
    liveAudioCapture.audioDetected = true;
    window.clearTimeout(systemAudioSignalTimer);
    systemAudioSignalTimer = undefined;
    setMessage('Computer audio detected.', false, 'live-audio-message');
  }
}

function updateLiveSourceNote() {
  const systemAudio = $('live-source-select').value === 'system';
  const replacementEnabled = $('replace-microphone').checked;
  $('mic-replacement-controls').hidden = systemAudio;
  $('mic-controls').hidden = systemAudio;
  $('mic-output-device-row').hidden = systemAudio || !replacementEnabled;
  $('mic-replacement-note').hidden = !replacementEnabled && directionHasVoice(currentStatus, currentDirection());
  $('mic-replacement-note').textContent = replacementEnabled
    ? ($('mic-output-device').value
      ? 'Select this same device as the microphone in your call app.'
      : 'Install a virtual microphone such as BlackHole, then refresh.')
    : 'Optional. Your regular microphone stays unchanged until you turn this on.';
  $('audio-output-status').hidden = !systemAudio;
  if (systemAudio) void refreshAudioOutputs();
  if (currentStatus) renderStatus(currentStatus);
}

function applyAudioSourcePreference(source, persist = false) {
  const selectedSource = source === 'system' ? 'system' : 'microphone';
  if (persist) localStorage.setItem('live-audio-source', selectedSource);
  if (!liveAudioCapture) $('live-source-select').value = selectedSource;
  $('audio-source-help').hidden = selectedSource !== 'system';
  updateLiveSourceNote();
}

async function refreshVirtualMicrophones() {
  const select = $('mic-output-device');
  const selected = localStorage.getItem('mic-output-device') || '';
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
      $('mic-replacement-note').textContent = 'Install a virtual microphone such as BlackHole, then refresh.';
      return;
    }
    for (const device of devices) select.append(new Option(device.name, String(device.id)));
    if (devices.some((device) => String(device.id) === selected)) select.value = selected;
    else {
      select.selectedIndex = 0;
      localStorage.setItem('mic-output-device', select.value);
    }
  } catch {
    select.replaceChildren(new Option('Could not find virtual microphones', ''));
    $('mic-replacement-note').textContent = 'Could not check audio devices. Restart Voice Bridge and refresh.';
  } finally {
    select.disabled = !select.options.length || !select.value;
    updateLiveSourceNote();
  }
}

async function refreshAudioOutputs() {
  const invoke = window.__TAURI__?.core?.invoke;
  const current = $('current-audio-output');
  const list = $('available-audio-outputs');
  if (!invoke) {
    current.textContent = 'Available in the desktop app';
    list.replaceChildren();
    return;
  }
  try {
    const payload = JSON.parse(await invoke('list_audio_outputs'));
    const outputs = Array.isArray(payload.outputs) ? payload.outputs : [];
    const active = outputs.find((output) => output.id === payload.current_output_id);
    current.textContent = active?.name || 'No output device found';
    list.replaceChildren();
    for (const output of outputs) {
      const item = document.createElement('li');
      const isCurrent = output.id === payload.current_output_id;
      item.textContent = isCurrent ? `${output.name} · Current` : output.name;
      item.classList.toggle('current', isCurrent);
      list.append(item);
    }
  } catch {
    current.textContent = 'Could not identify the current audio output.';
    list.replaceChildren();
  }
}

function openLiveAudioSocket(source, direction, micOutputDevice = '') {
  const params = new URLSearchParams({ source, direction });
  if (micOutputDevice) params.set('mic_output_device', micOutputDevice);
  const socket = new WebSocket(`ws://127.0.0.1:8765/ws/live-audio?${params}`);
  socket.binaryType = 'arraybuffer';
  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => reject(new Error('Could not connect to live speech processing.')), 5000);
    socket.addEventListener('open', () => { window.clearTimeout(timeout); resolve(socket); }, { once: true });
    socket.addEventListener('error', () => { window.clearTimeout(timeout); reject(new Error('Could not connect to live speech processing.')); }, { once: true });
    socket.addEventListener('close', (event) => {
      window.clearTimeout(timeout);
      if (socket !== liveAudioCapture?.socket) return;
      void stopLiveTranslation(false);
      if (event.reason) setMessage(event.reason, true, 'live-audio-message');
    });
  });
}

function flushLiveAudioSocket(socket) {
  if (!socket || socket.readyState !== WebSocket.OPEN) return Promise.resolve();
  return new Promise((resolve) => {
    const timeout = window.setTimeout(() => {
      socket.removeEventListener('message', onMessage);
      resolve();
    }, 2500);
    const onMessage = (event) => {
      try {
        if (JSON.parse(event.data).state !== 'flushed') return;
      } catch { return; }
      window.clearTimeout(timeout);
      socket.removeEventListener('message', onMessage);
      resolve();
    };
    socket.addEventListener('message', onMessage);
    socket.send('flush');
  });
}

async function startLiveTranslation() {
  const button = $('live-listen-button');
  const selectedSource = $('live-source-select').value;
  const replaceMicrophone = selectedSource === 'microphone' && $('replace-microphone').checked && currentStatus?.speech_output !== false && directionHasVoice(currentStatus, currentDirection());
  const micOutputDevice = replaceMicrophone ? $('mic-output-device').value : '';
  const pendingCapture = {};
  if (replaceMicrophone && !directionHasVoice(currentStatus, currentDirection())) {
    setMessage('Prepare the voice model in Models before using a virtual microphone.', true, 'live-audio-message');
    return;
  }
  if (replaceMicrophone && !micOutputDevice) {
    setMessage('Choose a virtual microphone first.', true, 'live-audio-message');
    return;
  }
  if (['downloading', 'warming'].includes(currentStatus?.model_setup?.state)) {
    setMessage('Wait for speech setup to finish.', true, 'live-audio-message');
    return;
  }
  if (!isModelsReady(currentStatus)) {
    setMessage('Prepare speech before starting live translation.', true, 'live-audio-message');
    return;
  }

  captureTransition = true;
  liveSessionIds.delete(selectedSource);
  button.disabled = true;
  button.textContent = 'Starting…';
  $('live-source-select').disabled = true;
  setMessage(selectedSource === 'system' ? 'Starting computer audio capture…' : 'Starting microphone…', false, 'live-audio-message');
  $('microphone-meter-wrap').hidden = selectedSource !== 'microphone';
  updateMicrophoneMeter(0, true);
  let micFellBack = false;
  try {
    if (selectedSource === 'system') {
      const invoke = window.__TAURI__?.core?.invoke;
      if (!invoke) throw new Error('Computer audio capture requires the macOS or Windows desktop app.');
      systemAudioCaptureError = undefined;
      systemAudioCaptureInfo = undefined;
      liveSourceStates.delete('system');
      liveAudioCapture = { source: 'system', starting: true };
      await invoke('start_system_audio_capture', { direction: $('direction').value });
      await waitForLiveStatus('system', 'listening');
      liveAudioCapture.starting = false;
      if (!liveAudioCapture.audioDetected) {
        systemAudioSignalTimer = window.setTimeout(() => {
          if (liveAudioCapture?.source !== 'system' || liveAudioCapture.audioDetected) return;
          const message = liveAudioCapture.audioStream
            ? 'Audio is reaching Voice Bridge, but it is silent. Play audio and check your output volume.'
            : systemAudioCaptureInfo
              ? `No audio reached the speech service. Last capture step: ${systemAudioCaptureInfo}`
              : 'No computer audio is reaching Voice Bridge. Play audio in another app and check the selected system output device.';
          setMessage(message, true, 'live-audio-message');
        }, 4500);
      }
    } else {
      if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
        throw new Error('This app cannot capture live microphone audio.');
      }
      const { stream, fellBack } = await window.VoiceAudio.getStream($('mic-noise-reduction').checked);
      micFellBack = fellBack;
      pendingCapture.stream = stream;
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) throw new Error('Audio capture is unavailable.');
      const context = new AudioContextClass({ sampleRate: 48_000, latencyHint: 'interactive' });
      pendingCapture.context = context;
      await context.resume();
      await context.audioWorklet.addModule(new URL('./pcm-capture-worklet.js', document.baseURI).href);
      const socket = await openLiveAudioSocket('microphone', $('direction').value, micOutputDevice);
      pendingCapture.socket = socket;
      if (socket.readyState !== WebSocket.OPEN) throw new Error('Could not connect to live speech processing.');
      const input = context.createMediaStreamSource(stream);
      const captureNode = new AudioWorkletNode(context, 'voice-bridge-pcm-capture', {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        channelCount: 2,
        channelCountMode: 'explicit',
        channelInterpretation: 'speakers',
      });
      captureNode.port.onmessage = (event) => {
        if (event.data?.type === 'level') {
          updateMicrophoneMeter(window.VoiceAudio.isMuted() ? 0 : event.data.value);
          return;
        }
        if (socket.readyState === WebSocket.OPEN) socket.send(window.VoiceAudio.silence(event.data));
      };
      input.connect(captureNode);
      liveAudioCapture = { source: 'microphone', stream, context, input, captureNode, socket };
      Object.keys(pendingCapture).forEach((key) => { pendingCapture[key] = undefined; });
      window.VoiceAudio.attach(liveAudioCapture, {
        noiseSuppression: $('mic-noise-reduction').checked,
        notify: (message, isError) => setMessage(message, isError, 'live-audio-message'),
        stop: () => stopLiveTranslation(false),
      });
    }
    button.disabled = false;
    $('live-source-select').disabled = true;
    $('replace-microphone').disabled = true;
    $('mic-output-device').disabled = true;
    button.dataset.recording = 'true';
    button.setAttribute('aria-pressed', 'true');
    button.textContent = 'Stop listening';
    $('stream-status').textContent = selectedSource === 'system'
      ? 'Listening to computer audio' : 'Listening to your microphone';
    const startMessage = selectedSource === 'system'
      ? (liveAudioCapture.audioDetected ? 'Computer audio detected.' : 'Listening to computer audio.')
      : replaceMicrophone
        ? 'Listening. Translated speech is going to the virtual microphone.'
        : 'Listening to your microphone.';
    setMessage(micFellBack ? 'Saved microphone unavailable. Using the default microphone.' : startMessage, false, 'live-audio-message');
  } catch (error) {
    pendingCapture.socket?.close();
    pendingCapture.stream?.getTracks().forEach((track) => track.stop());
    if (pendingCapture.context && pendingCapture.context.state !== 'closed') {
      try { await pendingCapture.context.close(); } catch { /* Release partially initialized capture. */ }
    }
    if (liveAudioCapture) await stopLiveTranslation(false);
    const message = error?.name === 'NotAllowedError'
      ? 'Allow microphone access to start live translation.'
      : error?.message || 'Could not start live translation.';
    setMessage(message, true, 'live-audio-message');
  } finally {
    captureTransition = false;
    if (!liveAudioCapture) {
      $('microphone-meter-wrap').hidden = true;
      button.disabled = false;
      button.textContent = 'Start listening';
      button.setAttribute('aria-pressed', 'false');
      $('live-source-select').disabled = false;
    }
  }
}

async function stopLiveTranslation(showMessage = true) {
  const capture = liveAudioCapture;
  if (!capture) return;
  liveAudioCapture = undefined;
  window.VoiceAudio.detach();
  captureTransition = true;
  const button = $('live-listen-button');
  button.disabled = true;
  button.removeAttribute('data-recording');
  button.setAttribute('aria-pressed', 'false');
  button.textContent = 'Finishing…';
  let stopError;
  try {
    if (capture.source === 'microphone') {
      capture.captureNode.disconnect();
      capture.input.disconnect();
      capture.stream.getTracks().forEach((track) => track.stop());
      await flushLiveAudioSocket(capture.socket);
      capture.socket.close();
      if (capture.context.state !== 'closed') await capture.context.close();
    } else if (capture.source === 'system') {
      window.clearTimeout(systemAudioSignalTimer);
      systemAudioSignalTimer = undefined;
      await window.__TAURI__?.core?.invoke('stop_system_audio_capture');
    }
  } catch (error) {
    stopError = error;
  } finally {
    captureTransition = false;
    $('microphone-meter-wrap').hidden = true;
    updateMicrophoneMeter(0, true);
    window.clearTimeout(systemAudioSignalTimer);
    systemAudioSignalTimer = undefined;
    button.textContent = 'Start listening';
    $('live-source-select').disabled = false;
    $('replace-microphone').disabled = false;
    $('mic-output-device').disabled = !$('replace-microphone').checked || !$('mic-output-device').value;
    $('stream-status').textContent = 'Not listening';
    applyAudioSourcePreference(localStorage.getItem('live-audio-source') || capture.source || 'microphone');
    button.disabled = false;
  }
  if (stopError) setMessage(stopError.message || 'Could not stop live audio capture.', true, 'live-audio-message');
  else if (showMessage) setMessage('Live translation stopped.', false, 'live-audio-message');
}

$('live-listen-button').addEventListener('click', () => {
  if (captureTransition || (currentStatus?.live_audio_active && !liveAudioCapture)) return;
  if (liveAudioCapture) void stopLiveTranslation();
  else void startLiveTranslation();
});

$('live-source-select').addEventListener('change', () => {
  applyAudioSourcePreference($('live-source-select').value, true);
});
$('menubar-at-startup').checked = localStorage.getItem('menubar-at-startup') === 'true';
$('menubar-at-startup').addEventListener('change', () => {
  localStorage.setItem('menubar-at-startup', String($('menubar-at-startup').checked));
});
$('replace-microphone').addEventListener('change', () => {
  localStorage.setItem('replace-microphone', String($('replace-microphone').checked));
  updateLiveSourceNote();
});
$('mic-output-device').addEventListener('change', () => {
  localStorage.setItem('mic-output-device', $('mic-output-device').value);
  updateLiveSourceNote();
});
$('refresh-virtual-microphones').addEventListener('click', () => void refreshVirtualMicrophones());
$('refresh-audio-outputs').addEventListener('click', () => void refreshAudioOutputs());
applyAudioSourcePreference(localStorage.getItem('live-audio-source') || 'microphone');
$('replace-microphone').checked = localStorage.getItem('replace-microphone') === 'true';
void refreshVirtualMicrophones();
updateLiveSourceNote();

function showView(viewId) {
  for (const view of document.querySelectorAll('.view')) {
    const active = view.id === viewId;
    view.hidden = !active;
    view.classList.toggle('active-view', active);
  }
  if (viewId === 'models-view') void refreshModelLibrary();
  for (const button of document.querySelectorAll('.nav-tab')) {
    const active = button.dataset.view === viewId;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
}

document.querySelectorAll('.nav-tab').forEach((button) => button.addEventListener('click', () => showView(button.dataset.view)));
document.querySelectorAll('[data-open-models]').forEach((button) => button.addEventListener('click', () => showView('models-view')));
document.querySelectorAll('[data-open-settings]').forEach((button) => button.addEventListener('click', () => showView('settings-view')));
document.querySelectorAll('[data-open-howto]').forEach((button) => button.addEventListener('click', () => showView('how-to-view')));
function openRequestedModels() {
  if (!localStorage.getItem('open-models-request')) return;
  localStorage.removeItem('open-models-request');
  showView('models-view');
}
window.addEventListener('storage', (event) => {
  if (event.key === 'open-models-request' && event.newValue) openRequestedModels();
});
openRequestedModels();

$('direction').value = localStorage.getItem('direction') || 'both';
const directionLabels = {
  both: 'English ↔ Chinese', zh: 'English → Chinese', en: 'Chinese → English',
  'en-ru': 'English → Russian', 'ru-en': 'Russian → English',
};
function renderDirectionSummary() {
  $('model-direction').value = currentDirection();
}
if (!Object.hasOwn(directionLabels, $('direction').value)) $('direction').value = 'both';
renderDirectionSummary();
$('direction').addEventListener('change', () => {
  localStorage.setItem('direction', currentDirection());
  renderDirectionSummary();
  modelPreparationRequestFailed = false;
  if (currentStatus) renderStatus(currentStatus);
});
$('model-direction').addEventListener('change', () => {
  $('direction').value = $('model-direction').value;
  $('direction').dispatchEvent(new Event('change'));
});

const stageLabels = { stt: 'Speech recognition', translation: 'Translation', tts: 'Voice synthesis' };
let selectedModelToDelete;
let modelLibraryRequest = 0;
let libraryModels = [];
let modelLibrarySignature = '';
let modelDownloadRequested = false;
const selectedDownloads = new Set();

function formatBytes(size) {
  if (size >= 1e9) return `${(size / 1e9).toFixed(1)} GB`;
  if (size >= 1e6) return `${Math.round(size / 1e6)} MB`;
  return size ? `${Math.ceil(size / 1000)} KB` : '';
}

// SenseVoice is installed in one step, so leftover files must be removed first.
const isDownloadable = (model) => !model.installed
  && !(model.id === 'sensevoice' && model.removable && Number(model.bytes) > 0);

async function downloadModels(ids) {
  if (modelDownloadRequested || !ids.length) return;
  modelDownloadRequested = true;
  $('download-message').textContent = '';
  renderModelLibrary(libraryModels);
  try {
    const response = await fetch(`${API}/api/models/download`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ids }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not start the download. Try again.');
    selectedDownloads.clear();
    if (currentStatus && result.model_setup) renderStatus({ ...currentStatus, model_setup: result.model_setup });
    await refreshStatus();
  } catch (error) {
    $('download-message').textContent = error instanceof TypeError
      ? 'Could not reach the local service. Try again.' : error.message;
  } finally {
    modelDownloadRequested = false;
    renderModelLibrary(libraryModels);
  }
}

function renderDownloadActions(models, blocked) {
  const missing = models.filter(isDownloadable);
  for (const id of selectedDownloads) if (!missing.some((model) => model.id === id)) selectedDownloads.delete(id);
  const picked = missing.filter((model) => selectedDownloads.has(model.id));
  for (const [id, label, chosen] of [['download-selected', 'Download selected', picked], ['download-all', 'Download all', missing]]) {
    const button = $(id);
    const size = formatBytes(chosen.reduce((total, model) => total + (Number(model.download_bytes) || 0), 0));
    button.hidden = !missing.length;
    button.disabled = blocked || !chosen.length;
    button.textContent = size ? `${label} (${size})` : label;
  }
}

function modelStateLabel(model, setup, busy) {
  if (busy && setup.stage === model.id) return 'Downloading…';
  const state = setup.downloads?.[model.id];
  if (busy && state === 'waiting') return 'Waiting';
  if (model.installed) return 'Installed';
  return state === 'failed' ? 'Download failed' : 'Not installed';
}

function renderModelLibrary(models) {
  libraryModels = models;
  const library = $('model-library');
  const setup = currentStatus?.model_setup || {};
  const busy = ['downloading', 'warming'].includes(setup.state);
  const blocked = !currentStatus || busy || modelDownloadRequested || Boolean(currentStatus.live_audio_active || liveAudioCapture);
  const focused = library.contains(document.activeElement) ? document.activeElement.dataset.focusKey : '';
  library.replaceChildren();
  library.classList.toggle('has-downloads', models.some(isDownloadable));
  renderDownloadActions(models, blocked);
  for (const stage of ['stt', 'translation', 'tts']) {
    const entries = models.filter((model) => model.stage === stage);
    if (!entries.length) continue;
    const section = document.createElement('section');
    section.className = 'model-group';
    const heading = document.createElement('h3');
    heading.textContent = stageLabels[stage];
    section.append(heading);
    for (const model of entries) {
      const row = document.createElement('div');
      row.className = 'model-row';
      const downloadable = isDownloadable(model);
      if (library.classList.contains('has-downloads')) {
        const pick = document.createElement(downloadable ? 'input' : 'span');
        if (downloadable) {
          pick.type = 'checkbox';
          pick.checked = selectedDownloads.has(model.id);
          pick.disabled = blocked;
          pick.dataset.focusKey = `pick-${model.id}`;
          pick.setAttribute('aria-label', `Select ${model.name}`);
          pick.addEventListener('change', () => {
            if (pick.checked) selectedDownloads.add(model.id);
            else selectedDownloads.delete(model.id);
            renderDownloadActions(libraryModels, blocked);
          });
        }
        row.append(pick);
      }
      const info = document.createElement('div');
      info.className = 'model-info';
      const name = document.createElement('strong');
      name.textContent = model.name;
      const detail = document.createElement('span');
      const label = modelStateLabel(model, setup, busy);
      if (label === 'Downloading…' && setup.stage_bytes) {
        detail.textContent = `${formatBytes(Math.min(setup.stage_bytes, setup.stage_total_bytes))} of ${formatBytes(setup.stage_total_bytes)}`;
      } else {
        detail.textContent = formatBytes(Number(model.installed ? model.bytes : model.download_bytes) || 0);
      }
      info.append(name, detail);
      if (model.id === 'stt') {
        const role = document.createElement('span');
        role.textContent = 'Whisper steps in when the faster recognizers are unsure.';
        info.append(role);
      }
      // The reason only matters when it explains why Remove is unavailable.
      if (model.installed && !model.removable && model.reason && (!busy || model.id === 'stt')) {
        const reason = document.createElement('span');
        reason.textContent = model.reason;
        info.append(reason);
      }
      const state = document.createElement('span');
      state.className = 'model-badge';
      state.classList.toggle('installed', label === 'Installed');
      state.classList.toggle('failed', label === 'Download failed');
      state.textContent = label;
      const action = document.createElement('button');
      action.className = 'button button-quiet';
      action.type = 'button';
      action.dataset.focusKey = `action-${model.id}`;
      if (downloadable) {
        action.textContent = 'Download';
        action.disabled = blocked;
        action.setAttribute('aria-label', `Download ${model.name}`);
        action.addEventListener('click', () => void downloadModels([model.id]));
      } else {
        action.textContent = 'Remove';
        action.disabled = blocked || !model.removable;
        action.setAttribute('aria-label', `Remove ${model.name}`);
        if (!model.removable) action.title = 'This model cannot be removed here.';
        action.addEventListener('click', () => {
          selectedModelToDelete = model;
          $('delete-model-name').textContent = localizeValue(model.name);
          $('delete-model-error').textContent = '';
          $('delete-model-dialog').showModal();
          $('cancel-delete-model').focus();
        });
      }
      row.append(info, state, action);
      section.append(row);
    }
    library.append(section);
  }
  if (!library.children.length) library.textContent = 'No local models found.';
  if (focused) library.querySelector(`[data-focus-key="${focused}"]`)?.focus();
}

async function refreshModelLibrary() {
  const request = ++modelLibraryRequest;
  try {
    const response = await fetch(`${API}/api/models`, { cache: 'no-store' });
    if (!response.ok) throw new Error('Could not load local models.');
    const result = await response.json();
    if (request === modelLibraryRequest) renderModelLibrary(Array.isArray(result.models) ? result.models : []);
  } catch {
    if (request === modelLibraryRequest) $('model-library').textContent = 'Could not load local models. Check the local service and refresh.';
  }
}
$('refresh-models').addEventListener('click', () => void refreshModelLibrary());
$('download-selected').addEventListener('click', () => void downloadModels([...selectedDownloads]));
$('download-all').addEventListener('click', () => void downloadModels(libraryModels.filter(isDownloadable).map((model) => model.id)));
$('cancel-delete-model').addEventListener('click', () => $('delete-model-dialog').close());
$('confirm-delete-model').addEventListener('click', async () => {
  if (!selectedModelToDelete) return;
  const confirm = $('confirm-delete-model');
  confirm.disabled = true;
  $('cancel-delete-model').disabled = true;
  try {
    const response = await fetch(`${API}/api/models/delete`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: selectedModelToDelete.id }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not remove this model.');
    ++modelLibraryRequest;
    renderModelLibrary(Array.isArray(result.models) ? result.models : []);
    $('delete-model-dialog').close();
    selectedModelToDelete = undefined;
    await refreshStatus();
    await refreshModelLibrary();
  } catch (error) {
    $('delete-model-error').textContent = error instanceof TypeError ? 'Could not reach the local service. Try again.' : error.message;
  } finally {
    confirm.disabled = false;
    $('cancel-delete-model').disabled = false;
  }
});
$('delete-model-dialog').addEventListener('cancel', (event) => {
  if ($('confirm-delete-model').disabled) event.preventDefault();
});
$('model-device').addEventListener('change', async () => {
  const select = $('model-device');
  const modelDevice = select.value;
  let saved = false;
  processorChangePending = true;
  select.disabled = true;
  $('device-message').textContent = 'Saving…';
  $('device-message').hidden = false;
  try {
    const response = await fetch(`${API}/api/settings/processor`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_device: modelDevice }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Could not save processor choice.');
    await refreshStatus();
    saved = true;
    $('device-message').textContent = 'Changes take effect next time you start listening.';
    $('device-message').hidden = false;
  } catch (error) {
    $('device-message').textContent = error.message || 'Could not save processor choice.';
    $('device-message').hidden = false;
  } finally {
    processorChangePending = false;
    if (currentStatus) {
      renderProcessorSettings(currentStatus, false);
      if (!saved) select.value = currentStatus.models?.requested_device || 'auto';
    }
  }
});

const advancedInputs = ['cpu-threads', 'recognition-beam', 'translation-beam', 'speech-pause'];
const micNoisePreference = $('mic-noise-reduction');
micNoisePreference.checked = localStorage.getItem('mic-noise-reduction') !== 'false';
micNoisePreference.addEventListener('change', () => {
  localStorage.setItem('mic-noise-reduction', String(micNoisePreference.checked));
});

function updateAdvancedValueLabels() {
  $('cpu-threads-value').textContent = $('cpu-threads').value;
  $('recognition-beam-value').textContent = $('recognition-beam').value;
  $('translation-beam-value').textContent = $('translation-beam').value;
  $('speech-pause-value').textContent = `${(Number($('speech-pause').value) / 1000).toFixed(2).replace(/0$/, '')} s`;
}

for (const id of advancedInputs) $(id).addEventListener('input', updateAdvancedValueLabels);
for (const id of advancedInputs) $(id).addEventListener('change', () => {
  if (['recognition-beam', 'translation-beam', 'speech-pause'].includes(id)) $('response-style').value = 'custom';
  saveAdvancedSettings();
});

$('response-style').addEventListener('change', () => {
  const profile = $('response-style').value;
  if (profile === 'quick') {
    $('recognition-beam').value = '1';
    $('translation-beam').value = '1';
    $('speech-pause').value = '350';
  } else if (profile === 'balanced') {
    $('recognition-beam').value = '2';
    $('translation-beam').value = '2';
    $('speech-pause').value = '500';
  } else if (profile === 'accurate') {
    $('recognition-beam').value = '4';
    $('translation-beam').value = '3';
    $('speech-pause').value = '750';
  }
  updateAdvancedValueLabels();
  saveAdvancedSettings();
});
$('speech-detection').addEventListener('change', () => void saveAdvancedSettings());
for (const [id, key] of [['whisper-refinement', 'whisper_refinement'], ['speech-output', 'speech_output']]) {
  $(id).addEventListener('change', () => void saveAdvancedSettings({ [key]: $(id).checked }, true));
}

for (const id of ['caption-size', 'caption-density']) {
  $(id).addEventListener('change', () => {
    localStorage.setItem(id, $(id).value);
    applyCaptionPreferences();
  });
}

let glossaryEntries = [];
let glossaryEnabled = true;
let glossarySaveInFlight = false;
let glossarySaveQueued = false;

function renderGlossary() {
  const list = $('glossary-list');
  list.replaceChildren();
  for (const [index, entry] of glossaryEntries.entries()) {
    const item = document.createElement('li');
    const description = document.createElement('span');
    description.dataset.userContent = 'true';
    description.textContent = `${entry.source_term} (${entry.source_language.toUpperCase()}) → ${entry.target_term} (${entry.target_language.toUpperCase()})`;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'text-link';
    remove.textContent = 'Remove';
    remove.setAttribute('aria-label', `Remove glossary term ${entry.source_term}`);
    remove.addEventListener('click', () => {
      glossaryEntries.splice(index, 1);
      void saveGlossary();
    });
    description.dataset.userContent = 'true';
    item.append(description, remove);
    list.append(item);
  }
  $('glossary-enabled').checked = glossaryEnabled;
}

async function loadGlossary() {
  try {
    const response = await fetch(`${API}/api/settings/glossary`, { cache: 'no-store' });
    if (!response.ok) throw new Error('Could not load glossary settings.');
    const result = await response.json();
    glossaryEntries = Array.isArray(result.entries) ? result.entries : [];
    glossaryEnabled = result.enabled !== false;
    renderGlossary();
  } catch (error) {
    $('glossary-message').textContent = error.message || 'Could not load glossary settings.';
  }
}

async function saveGlossary() {
  if (glossarySaveInFlight) {
    glossarySaveQueued = true;
    return;
  }
  glossarySaveInFlight = true;
  $('glossary-message').textContent = 'Saving glossary…';
  try {
    const response = await fetch(`${API}/api/settings/glossary`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: glossaryEnabled, entries: glossaryEntries }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Could not save glossary.');
    if (!glossarySaveQueued) {
      glossaryEntries = result.entries;
      renderGlossary();
    }
    $('glossary-message').textContent = glossaryEntries.length
      ? 'Saved on this device. Exact terms apply to new phrases.'
      : 'Saved on this device. Add terms to keep names consistent.';
  } catch (error) {
    $('glossary-message').textContent = error.message || 'Could not save glossary.';
  } finally {
    glossarySaveInFlight = false;
    if (glossarySaveQueued) {
      glossarySaveQueued = false;
      void saveGlossary();
    }
  }
}

$('glossary-enabled').addEventListener('change', () => {
  glossaryEnabled = $('glossary-enabled').checked;
  void saveGlossary();
});
$('add-glossary-entry').addEventListener('click', () => {
  const sourceTerm = $('glossary-source-term').value.trim();
  const targetTerm = $('glossary-target-term').value.trim();
  const sourceLanguage = $('glossary-source-language').value;
  const targetLanguage = $('glossary-target-language').value;
  if (!sourceTerm || !targetTerm) {
    $('glossary-message').textContent = 'Enter a term and its preferred translation.';
    return;
  }
  if (sourceLanguage === targetLanguage) {
    $('glossary-message').textContent = 'Choose two different languages.';
    return;
  }
  glossaryEntries.push({ source_language: sourceLanguage, target_language: targetLanguage, source_term: sourceTerm, target_term: targetTerm });
  $('glossary-source-term').value = '';
  $('glossary-target-term').value = '';
  void saveGlossary();
});

async function saveAdvancedSettings(payload, voiceOption = false) {
  if (advancedSettingsPending || processorChangePending) return;
  const values = payload || {
    cpu_threads: Number($('cpu-threads').value),
    whisper_beam_size: Number($('recognition-beam').value),
    translation_beam_size: Number($('translation-beam').value),
    vad_silence_ms: Number($('speech-pause').value),
    vad_mode: Number($('speech-detection').value),
  };
  const note = $(voiceOption ? 'voice-options-status' : 'advanced-settings-note');
  settingsRevision++;
  advancedSettingsPending = true;
  if (!voiceOption) advancedSaveError = '';
  $('live-listen-button').disabled = true;
  note.textContent = 'Saving processing settings…';
  if (currentStatus) renderAdvancedSettings(currentStatus, false);
  try {
    const response = await fetch(`${API}/api/settings/advanced`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(values),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Could not save processing settings.');
    if (currentStatus) {
      for (const key of ['whisper_refinement', 'speech_output', 'vad_silence_ms', 'vad_mode']) {
        if (key in values) currentStatus[key] = values[key];
      }
      for (const key of ['cpu_threads', 'whisper_beam_size', 'translation_beam_size']) {
        if (key in values) currentStatus.models[key] = values[key];
      }
    }
    await refreshStatus();
    note.textContent = 'Changes apply next time you start listening.';
  } catch (error) {
    const message = error.message || 'Could not save processing settings.';
    if (!voiceOption) advancedSaveError = message;
    note.textContent = message;
  } finally {
    advancedSettingsPending = false;
    settingsRevision++;
    if (currentStatus) {
      $('cpu-threads').value = String(currentStatus.models?.cpu_threads || 4);
      $('recognition-beam').value = String(currentStatus.models?.whisper_beam_size || 2);
      $('translation-beam').value = String(currentStatus.models?.translation_beam_size || 2);
      $('speech-pause').value = String(currentStatus.vad_silence_ms || 500);
      $('speech-detection').value = String(currentStatus.vad_mode ?? 2);
      renderAdvancedSettings(currentStatus, false, true);
      renderStatus(currentStatus);
    }
  }
}

$('transcript-list').addEventListener('click', async (event) => {
  const copyButton = event.target.closest('.copy-button');
  if (copyButton) {
    const item = copyButton.closest('.transcript-item');
    const text = [item.querySelector('.source-text').textContent,
      item.dataset.hasTranslation === 'true' && item.querySelector('.translated-text').textContent,
    ].filter(Boolean).join('\n');
    copyButton.textContent = await copyText(text) ? 'Copied' : 'Could not copy';
    window.setTimeout(() => { copyButton.textContent = 'Copy'; }, 1500);
    return;
  }
  const button = event.target.closest('.replay-button');
  if (!button || button.disabled || button.hidden) return;
  if (button.dataset.localAudio === 'true') {
    const card = button.closest('.transcript-item');
    if (card?.localAudioSource) {
      stopLocalAudio(card);
      setMessage('Translated speech stopped.', false, 'live-audio-message');
      return;
    }
    try {
      await playLocalAudio(card);
    } catch {
      setMessage('Could not play translated speech.', true, 'live-audio-message');
    }
    return;
  }
});
$('prepare-models').addEventListener('click', () => {
  void requestModelPreparation();
});

function clearTranscript() {
  if (activeLocalPlaybackCard) stopLocalAudio(activeLocalPlaybackCard);
  for (const item of $('transcript-list').querySelectorAll('.transcript-item')) {
    if (item.dataset.transcriptId) clearedTranscriptIds.add(item.dataset.transcriptId);
  }
  if (clearedTranscriptIds.size > 2000) clearedTranscriptIds.clear();
  showEmptyTranscript();
  phraseCount = 0;
  transcriptExportRecords = [];
  $('export-captions').disabled = true;
  $('copy-captions').disabled = true;
  $('clear-button').disabled = true;
  followLatest = true;
  updateJumpButton();
  $('caption-export-status').textContent = '';
  $('phrase-count').textContent = '0 phrases';
}
$('clear-button').addEventListener('click', () => {
  if (!transcriptExportRecords.length) { clearTranscript(); return; }
  $('clear-caption-dialog').showModal();
  $('cancel-clear-captions').focus();
});
$('cancel-clear-captions').addEventListener('click', () => $('clear-caption-dialog').close());
$('confirm-clear-captions').addEventListener('click', () => {
  clearTranscript();
  $('clear-caption-dialog').close();
});
function captionsAsText() {
  // Phrases can finish out of order; save them in the order they were spoken.
  const spoken = [...transcriptExportRecords].sort((a, b) => a.startedAt - b.startedAt);
  const lines = spoken.map((item) => {
    const direction = item.sourceLanguage && item.targetLanguage
      ? `${item.sourceLanguage.toUpperCase()} → ${item.targetLanguage.toUpperCase()}`
      : localizeValue('Translation');
    return [
      `[${item.timestamp}] ${localizeValue(item.speaker)} · ${direction}`,
      item.source ? `${localizeValue('Original')}: ${item.source}` : '',
      item.translated ? `${localizeValue('Translation')}: ${item.translated}` : '',
    ].filter(Boolean).join('\n');
  });
  return lines.join('\n\n');
}
$('copy-captions').addEventListener('click', async () => {
  if (!transcriptExportRecords.length) return;
  $('caption-export-status').textContent = await copyText(captionsAsText())
    ? 'Captions copied.' : 'Could not copy';
});
$('export-captions').addEventListener('click', () => {
  if (!transcriptExportRecords.length) return;
  const blob = new Blob([captionsAsText()], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  link.href = url;
  link.download = `voice-bridge-captions-${stamp}.txt`;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  $('caption-export-status').textContent = 'Captions saved to Downloads. This copy is only created when you choose Save captions.';
});


function connectSocket() {
  socket = new WebSocket('ws://127.0.0.1:8765/ws');
  socket.onmessage = (message) => {
    let event;
    try { event = JSON.parse(message.data); } catch { return; }
    if (event.type === 'transcript') {
      addTranscript(event);
    }
    else if (event.type === 'transcript_partial') addTranscript(event);
    else if (event.type === 'transcript_audio') addTranscriptAudio(event);
    else if (event.type === 'transcript_discard') discardTranscript(event);
    else if (event.type === 'live_status') {
      if (isStaleLiveStatus(event)) return;
      recordLiveStatus(event);
      if (event.state === 'stopped' && event.source === liveAudioCapture?.source) {
        void stopLiveTranslation(false);
        const message = event.source === 'system'
          ? (systemAudioCaptureError || 'Computer audio capture stopped. Check the system audio permissions and output device, then restart the app.')
          : 'Live audio capture stopped. Check the selected source permission.';
        setMessage(message, true, 'live-audio-message');
      }
    }
    else if (event.type === 'error' || event.type === 'warning') setMessage(event.message, true, 'live-audio-message');
    else if (event.type === 'status') refreshStatus();
  };
  socket.onclose = () => setTimeout(connectSocket, 1800);
}

window.addEventListener('storage', (event) => {
  if (event.key === 'live-audio-source') {
    const selectedSource = event.newValue === 'system' ? 'system' : 'microphone';
    $('audio-source-help').hidden = selectedSource !== 'system';
    if (!liveAudioCapture) applyAudioSourcePreference(selectedSource);
  }
  if (event.key === 'direction' && !liveAudioCapture) {
    $('direction').value = Object.hasOwn(directionLabels, event.newValue) ? event.newValue : 'both';
    renderDirectionSummary();
    if (currentStatus) renderStatus(currentStatus);
  }
  if (event.key === 'menubar-at-startup') {
    $('menubar-at-startup').checked = event.newValue === 'true';
  }
});

if (localStorage.getItem('menubar-at-startup') === 'true' && window.__TAURI__?.core?.invoke) {
  window.setTimeout(() => {
    void window.__TAURI__.core.invoke('show_menu_bar_controls').catch(() => {});
  }, 350);
}

showEmptyTranscript();
connectSocket();
refreshStatus();
void loadGlossary();
setInterval(refreshStatus, 1800);
