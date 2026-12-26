# Models and licenses

Voice Bridge downloads models and runs them locally. Most go to `models/`; Whisper and the source files for OPUS-MT go to the Hugging Face cache (by default `~/.cache/huggingface`). Stop listening before downloading or removing models.

**Models** gives you two ways to download:

- **Prepare models** gets everything the selected translation direction needs.
- The local library downloads single models. Use **Download** on a row, tick several and choose **Download selected**, or choose **Download all** for everything that is missing.

Downloads run one after another and show their size. If one fails, the others continue and you can retry it from its row.

## What runs

| Stage | Model |
| --- | --- |
| Live English and Chinese speech | X-ASR streaming Zipformer |
| Live Russian speech | Streaming T-One |
| Finished English and Russian captions | GigaAM v4, with Whisper as the fallback |
| Speech detection | Silero VAD (bundled with faster-whisper) |
| Translation | OPUS-MT for English to Chinese; QuickMT for Chinese to English and both Russian directions |
| Voice | Piper for English, Chinese and Russian; Melo for Chinese sentences that contain English words |

Finished English and Russian captions use GigaAM when it agrees with what the live recognizer heard. Whisper takes over for unclear speech and for phrases in a language your glossary has terms for.

With SenseVoice installed, a phrase under 2 seconds skips Whisper when a second recognizer hears the same words: GigaAM for English, X-ASR for Chinese.

On Apple computers, the speech recognizers other than Whisper and all voices run on the CPU. The Russian models fail in CoreML, and the Melo voice is no faster there.

The Piper English and Chinese voices generate speech about six times faster than Melo on an Apple M2 Pro, and the app's recognizers transcribed them back with fewer errors (4.8% against 25.8% of words in English, 6.0% against 8.7% of characters in Chinese, 30 sentences each). The Chinese one skips English words, so Melo reads those sentences when it is installed. **Prepare models** downloads only the Piper voices. Download **English / Chinese voice** (Melo) from the local library if your Chinese captions contain English names.

An optional SenseVoice model shows earlier English and Chinese previews and produces the final Chinese caption, where it is faster and more accurate than Whisper small. **Prepare models** does not include it, so download it from the local library. Whisper handles Chinese when SenseVoice is not installed or your glossary has Chinese terms.

The app also includes a small acoustic matcher for a limited set of short phrases. Its references come from the Melo voice. It falls back to Whisper when it cannot match a phrase confidently. Results can vary across speakers and recording conditions.

## Licenses

The repository's [MIT License](../LICENSE) covers the code only. Model weights have separate terms. Review the model cards and keep required notices when redistributing them.

| Model | License |
| --- | --- |
| [Whisper small](https://huggingface.co/Systran/faster-whisper-small) | MIT |
| [OPUS-MT English to Chinese](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh) | Apache 2.0 |
| [OPUS-MT Chinese to English](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en) (optional) | CC BY 4.0, attribution required |
| QuickMT [Chinese to English](https://huggingface.co/quickmt/quickmt-zh-en), [English to Russian](https://huggingface.co/quickmt/quickmt-en-ru), [Russian to English](https://huggingface.co/quickmt/quickmt-ru-en) | CC BY 4.0, attribution required |
| [X-ASR](https://huggingface.co/GilgameshWind/X-ASR-zh-en) (live English and Chinese speech) | Apache 2.0 |
| [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4) (English and Russian captions) | MIT |
| [T-One](https://huggingface.co/t-tech/T-one) (Russian speech) | Apache 2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| Melo TTS (English and Chinese voice) | MIT, notice below |
| [Piper `en_US-ljspeech`](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD) (English voice) | Public domain; its download includes eSpeak NG data (GPL-3.0) |
| [Piper `zh_CN-chaowen`](https://huggingface.co/rhasspy/piper-voices/blob/main/zh/zh_CN/chaowen/medium/MODEL_CARD) (Chinese voice) | CC0 |
| [Piper `ru_RU-ruslan`](https://huggingface.co/rhasspy/piper-voices/blob/main/ru/ru_RU/ruslan/medium/MODEL_CARD) (Russian voice) | **CC BY-NC-SA 4.0: noncommercial use only** (see below) |
| [SenseVoice](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) (optional) | FunASR Model License |

**Russian voice.** The Piper voice was trained on the [RUSLAN corpus](https://ruslan-corpus.github.io/), which is licensed CC BY-NC-SA 4.0. Treat the voice as noncommercial: do not use it in a commercial product or service. Its download also includes eSpeak NG data, and [eSpeak NG](https://github.com/espeak-ng/espeak-ng) is GPL-3.0.

**SenseVoice.** The FunASR Model License is not a standard open source license. It requires attribution and keeping model names, and describes the software as provided for reference and learning. Read it before commercial use.

Keep the license files supplied with voice and speech model archives. Check the specific model terms before distributing a packaged app.

### MeloTTS notice

`app/phrase_templates.npz` in this repository contains acoustic fingerprints of short phrases, built only from the app's Melo text-to-speech voice. The voice is converted from [MeloTTS](https://github.com/myshell-ai/MeloTTS):

```text
Copyright (c) 2024 MyShell.ai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Model tools

For a terminal installation of SenseVoice, run

```sh
uv run --extra desktop --extra local-cpu python -m scripts.prepare_sensevoice
```

For Russian models, run

```sh
uv run --extra desktop --extra local-cpu --extra convert python scripts/download_russian_models.py
```

Add `--direction en-ru` or `--direction ru-en` to prepare one direction.

See the [Russian model review](russian-translation-model-review.md) and [Chinese translation review](chinese-to-english-translation-review.md) for earlier comparisons.
