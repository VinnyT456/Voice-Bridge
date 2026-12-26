# Settings

Use **Settings** to adjust speed, quality, and phrase pauses. Use **Voice** to control refinement and speech output. For defaults, edit `.env` and restart the app. Processor and processing changes made in the app are written back to `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `WHISPER_MODEL` | `small` | Multilingual speech recognition model used to refine the live transcript. `base` is faster with lower recognition quality; `medium` can improve quality at higher CPU and memory cost. |
| `WHISPER_REFINEMENT` | `true` | Recognize each finished phrase again with a more accurate model (GigaAM, SenseVoice, or Whisper). Set to `false` for faster streaming captions. |
| `SPEECH_OUTPUT` | `true` | Generate translated speech. Set to `false` for captions only; virtual microphone output is unavailable. |
| `MODEL_DEVICE` | `auto` | `auto`, `cpu`, `mps`, or `cuda` for STT and translation. Auto prefers CUDA, then Apple MPS, then CPU. |
| `CPU_THREADS` | CPU count (4 in `.env.example`) | CPU threads shared across model workers. Each worker receives an even share. |
| `PIPELINE_WORKERS` | `2` | Worker or thread count passed to the Whisper and translation models, from 1 to 4. `CPU_THREADS` is divided by this number. It is also how many finished phrases are translated at once. |
| `WHISPER_BEAM_SIZE` | `2` | Search width for Whisper. Higher values can improve recognition at added latency. On Apple MPS, 2 and 3 run as 4, which is faster there. |
| `TRANSLATION_BEAM_SIZE` | `2` | Search width for English→Chinese translation. On Apple MPS, 2 and 3 run as 4, which is faster there. `1` (Fastest) is about 2.5 times faster and slightly less accurate. The QuickMT directions always use `1`: on 40 short sentences it scored within 0.7 chrF of width 4. |
| `TTS_PROVIDER` | `auto` | `auto`, `cpu`, `cuda`, or `coreml`/`mps`. Auto uses CUDA with a CUDA device and the CPU otherwise; CoreML was no faster and some voices fail in it. It falls back to CPU if the installed sherpa-onnx build lacks that provider. |
| `VAD_MODE` | `2` | Speech detection strictness from 0 to 3. Higher values ignore more noise and may miss quiet speech. |
| `VAD_SILENCE_MS` | `500` | Silence duration that ends a phrase. The Settings control allows 300–1,000 ms. Computer audio adapts it: phrases under 2 seconds wait at least 600 ms, and phrases over 7 seconds end after at most 300 ms. |
| `STREAMING_STT_MODEL_DIR` | `models/asr/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05` | Live English and Chinese recognizer. The folder name of the model used by earlier versions is replaced with this default. |
| `GIGAAM_MODEL_DIR` | `models/asr/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28` | Recognizer for finished English and Russian captions. |
| `SENSEVOICE_MODEL_DIR` | `models/asr/sensevoice-small-int8` | Optional model for short-phrase previews and final Chinese captions. Custom locations are protected from installation and removal by the app. |
| `MARIAN_EN_ZH_DIR` / `MARIAN_ZH_EN_DIR` | `models/marian/...` | Converted int8 model folders. |
| `MARIAN_EN_ZH_ID` / `MARIAN_ZH_EN_ID` | `Helsinki-NLP/opus-mt-en-zh` / `Helsinki-NLP/opus-mt-zh-en` | Hugging Face model IDs for the OPUS-MT models. |
| `ZH_EN_TRANSLATION_ENGINE` | `quickmt` | Use `quickmt` for Chinese→English or `opus-mt` for the existing Marian model. |
| `QUICKMT_ZH_EN_DIR` / `QUICKMT_ZH_EN_ID` | `models/quickmt/zh-en-ct2` / `quickmt/quickmt-zh-en` | QuickMT model destination and Hugging Face model ID. Speech setup downloads only the inference files (about 410 MB), not the training checkpoints. |
| `QUICKMT_EN_RU_DIR` / `QUICKMT_EN_RU_ID` | `models/quickmt/en-ru-ct2` / `quickmt/quickmt-en-ru` | English→Russian QuickMT checkpoint and destination. |
| `QUICKMT_RU_EN_DIR` / `QUICKMT_RU_EN_ID` | `models/quickmt/ru-en-ct2` / `quickmt/quickmt-ru-en` | Russian→English QuickMT checkpoint and destination. |
| `RUSSIAN_STREAMING_STT_MODEL_DIR` | `models/asr/sherpa-onnx-streaming-t-one-russian-2025-09-08` | Streaming Russian recognition model used for Russian→English. |
| `TTS_MODEL_DIR` | `models/tts/vits-melo-tts-zh_en` | Melo voice, used for Chinese with English words, or when the fast voices are missing. |
| `FAST_TTS_MODEL_DIR` | `models/tts/piper-en-zh` | Fast English and Chinese voices, in `en/` and `zh/` folders. |
| `RUSSIAN_TTS_MODEL_DIR` | `models/tts/vits-piper-ru_RU-ruslan-medium` | Russian speech model used for English→Russian. |

## Latency and devices

The live recognizer processes audio as you speak. The app can show a preview while it prepares the final translation. Only the final translation is spoken.

Speech is detected with Silero VAD, which ships with faster-whisper, and falls back to WebRTC VAD if it cannot load. The final recognition pass starts early during a pause and is discarded if speech resumes.

The default pause is 500 ms. Shorter pauses finish phrases sooner and can split speech more often. Higher beam sizes can improve accuracy at the cost of speed.

Automatic device selection prefers CUDA, then Apple MPS, then CPU when available. MPS support depends on the installed runtime. Change the device in Settings before preparing models.

When translation falls behind, the oldest waiting phrases are skipped and counted under **Settings → Timing and health**, which also shows latency and queue wait.
