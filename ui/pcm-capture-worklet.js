class VoiceBridgePcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.phase = 0;
    this.left = [];
    this.right = [];
    this.frameCount = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels || channels.length === 0 || channels[0].length === 0) return true;
    const leftInput = channels[0];
    const rightInput = channels[1] || leftInput;
    const inputRate = sampleRate;

    for (let index = 0; index < leftInput.length; index += 1) {
      this.phase += 48_000;
      while (this.phase >= inputRate) {
        this.phase -= inputRate;
        this.left.push(leftInput[index]);
        this.right.push(rightInput[index]);
        this.frameCount += 1;
        if (this.frameCount === 960) this.flush();
      }
    }
    return true;
  }

  flush() {
    const pcm = new Int16Array(960 * 2);
    let energy = 0;
    for (let index = 0; index < 960; index += 1) {
      const left = Math.max(-1, Math.min(1, this.left[index]));
      const right = Math.max(-1, Math.min(1, this.right[index]));
      energy += (left * left + right * right) / 2;
      pcm[index * 2] = left < 0 ? left * 32768 : left * 32767;
      pcm[index * 2 + 1] = right < 0 ? right * 32768 : right * 32767;
    }
    this.port.postMessage({ type: 'level', value: Math.sqrt(energy / 960) });
    this.port.postMessage(pcm.buffer, [pcm.buffer]);
    this.left = [];
    this.right = [];
    this.frameCount = 0;
  }
}

registerProcessor('voice-bridge-pcm-capture', VoiceBridgePcmCapture);
