// Microphone choice, mute and "Stop speaking", shared by the main window and quick controls.
window.VoiceAudio = (() => {
  const DEVICE_KEY = 'mic-device';
  const invoke = window.__TAURI__?.core?.invoke;
  const element = (id) => document.getElementById(id);
  const select = element('mic-device-select');
  let muted = false;
  let current;
  let recovering = false;

  function savedChoice() {
    try { return JSON.parse(localStorage.getItem(DEVICE_KEY)) || {}; } catch { return {}; }
  }

  async function microphones() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((device) => device.kind === 'audioinput' && device.deviceId && device.deviceId !== 'default');
    } catch {
      return [];
    }
  }

  // WebKit can change device IDs between launches, so the name is a fallback.
  const findChoice = (devices, choice) => devices.find((device) => device.deviceId === choice.id)
    || devices.find((device) => choice.label && device.label === choice.label);

  async function refresh() {
    const devices = await microphones();
    const choice = savedChoice();
    const found = findChoice(devices, choice);
    const option = (label, value) => {
      const item = new Option(label, value);
      // Real device names are never translated; "Microphone 1" is ours.
      if (!/^Microphone \d+$/.test(label)) item.dataset.userContent = 'true';
      return item;
    };
    const options = devices.map((device, index) => option(device.label || `Microphone ${index + 1}`, device.deviceId));
    // Names stay hidden until microphone access is granted; keep showing the saved one.
    if (choice.id && !found) options.push(option(choice.label || choice.id, choice.id));
    select.replaceChildren(new Option('System default microphone', ''), ...options);
    select.value = found?.deviceId || choice.id || '';
  }

  async function getStream(noiseSuppression) {
    const audio = { channelCount: 1, echoCancellation: true, noiseSuppression, autoGainControl: true };
    const open = (deviceId) => navigator.mediaDevices.getUserMedia({
      audio: deviceId ? { ...audio, deviceId: { exact: deviceId } } : audio,
    });
    const choice = savedChoice();
    const deviceId = choice.id ? findChoice(await microphones(), choice)?.deviceId || choice.id : '';
    let stream;
    let fellBack = false;
    try {
      stream = await open(deviceId);
    } catch (error) {
      if (!deviceId || !['OverconstrainedError', 'NotFoundError'].includes(error.name)) throw error;
      stream = await open();
      fellBack = true;
      // Access is granted now, so the saved microphone may be findable by name.
      const found = findChoice(await microphones(), choice);
      if (found) {
        try {
          const chosen = await open(found.deviceId);
          stream.getTracks().forEach((track) => track.stop());
          stream = chosen;
          fellBack = false;
        } catch { /* Keep the default microphone. */ }
      }
    }
    void refresh();
    return { stream, fellBack };
  }

  function watchTrack(session) {
    session.capture.stream.getAudioTracks()[0]?.addEventListener('ended', () => {
      if (current === session) void recover();
    });
  }

  // Keeps the live session open and swaps in another microphone.
  async function recover() {
    const session = current;
    if (!session || recovering) return;
    recovering = true;
    try {
      const { stream, fellBack } = await getStream(session.noiseSuppression);
      if (current !== session) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      const { capture } = session;
      capture.input.disconnect();
      capture.stream.getTracks().forEach((track) => track.stop());
      capture.stream = stream;
      capture.input = capture.context.createMediaStreamSource(stream);
      capture.input.connect(capture.captureNode);
      watchTrack(session);
      // Without a fallback, a saved choice means that same microphone reopened.
      session.notify(savedChoice().id && !fellBack
        ? 'Microphone reconnected.'
        : 'Microphone disconnected. Switched to the default microphone.', false);
    } catch {
      if (current !== session) return;
      await session.stop();
      session.notify('Microphone disconnected. Listening stopped.', true);
    } finally {
      recovering = false;
    }
  }

  function attach(capture, { noiseSuppression, notify, stop }) {
    current = { capture, noiseSuppression, notify, stop };
    select.disabled = true;
    watchTrack(current);
  }

  function detach() {
    current = undefined;
    select.disabled = false;
  }

  function showMuted(value) {
    muted = Boolean(value);
    const button = element('mute-button');
    button.textContent = muted ? 'Unmute mic' : 'Mute mic';
    button.setAttribute('aria-pressed', String(muted));
    element('mute-note').hidden = !muted;
  }

  const stopLocalSpeech = () => window.dispatchEvent(new Event('voice-stop-speech'));

  navigator.mediaDevices?.addEventListener?.('devicechange', async () => {
    await refresh();
    const track = current?.capture.stream.getAudioTracks()[0];
    if (!track) return;
    const id = track.getSettings?.().deviceId;
    const devices = await microphones();
    const missing = id && id !== 'default' && devices.length && !devices.some((device) => device.deviceId === id);
    if (track.readyState === 'ended' || missing) void recover();
  });
  select.addEventListener('change', () => {
    const label = select.selectedOptions[0]?.textContent || '';
    if (select.value) localStorage.setItem(DEVICE_KEY, JSON.stringify({ id: select.value, label }));
    else localStorage.removeItem(DEVICE_KEY);
  });
  element('mute-button').addEventListener('click', () => {
    if (invoke) void invoke('set_mic_muted', { muted: !muted });
    else showMuted(!muted);
  });
  element('stop-speech-button').addEventListener('click', () => {
    stopLocalSpeech();
    localStorage.setItem('stop-speech', String(Date.now()));
    void fetch('http://127.0.0.1:8765/api/speech/stop', { method: 'POST' }).catch(() => {});
  });
  window.addEventListener('storage', (event) => {
    if (event.key === 'stop-speech') stopLocalSpeech();
    if (event.key === DEVICE_KEY) void refresh();
  });
  if (invoke) {
    void window.__TAURI__.event.listen('mic-mute-changed', (event) => showMuted(event.payload))
      .then(() => invoke('mic_mute_state'))
      .then(([value, registered]) => {
        showMuted(value);
        element('mute-shortcut').hidden = !registered;
        element('mute-shortcut-missing').hidden = registered;
        element('mute-shortcut-key').textContent = /Mac/.test(navigator.platform) ? '⌘⌥⇧M' : 'Ctrl+Alt+Shift+M';
      })
      .catch(() => {});
  }
  void refresh();

  return {
    getStream,
    attach,
    detach,
    isMuted: () => muted,
    // Muting sends silence, not nothing, so the server can still end the open phrase.
    silence: (pcm) => (muted ? new ArrayBuffer(pcm.byteLength) : pcm),
  };
})();
