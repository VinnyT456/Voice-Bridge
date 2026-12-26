# Chinese-to-English translation review

Reviewed 2026-11-28. This records the current local translation and a short review of realistic accuracy improvements for the live transcript pipeline.

## Test input

The comparison used one long, unpunctuated sentence mixing English and Traditional Chinese.

## Current local model

- Model: `Helsinki-NLP/opus-mt-zh-en` (MarianMT/OPUS-MT, about 77.5M parameters)
- Local format: CTranslate2 int8; local `model.bin` is about 76 MB
- Inference: ran the existing local translation path on CPU because MPS is unavailable in this environment

## Model options

| Model | Size | What is known |
| --- | ---: | --- |
| `Helsinki-NLP/opus-mt-zh-en` | 77.5M parameters | Current local baseline |
| `quickmt/quickmt-zh-en` | 200M parameters | Tested locally using CTranslate2 and SentencePiece. |
| `agentlans/zhtw-en` | 77.5M parameters | Fine-tuned from OPUS-MT for Traditional Chinese, including Taiwanese-style text; intended for individual sentences. Its card warns that long unsegmented text and slang can reduce quality. The weights are not installed locally, and no hosted inference provider is available, so it was not run. |

For a warm CPU comparison on this host using the test input, both models used beam size 2, two intra-op threads, and were loaded before timing. Across three runs, median decode time was **230 ms for QuickMT** and **355 ms for OPUS-MT**, about **35% lower latency (1.54× faster)** for QuickMT. This is a single-sentence comparison, not a general benchmark; timing varies by computer and sentence.

The QuickMT model card reports FLORES200 devtest scores of BLEU 30.00 / chrF2 58.42 / COMET22 86.72 for QuickMT, compared with 22.99 / 53.98 / 84.60 for OPUS-MT. Treat these as a promising benchmark signal, not a guarantee for conversational audio. The card reports 200M parameters for QuickMT and 77.5M for OPUS-MT. See the [QuickMT model card](https://huggingface.co/quickmt/quickmt-zh-en) and the [OPUS-MT model card](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en).

The most relevant same-size candidate found is [agentlans/zhtw-en](https://huggingface.co/agentlans/zhtw-en). Its model card says it is fine-tuned on the `agentlans/en-zhtw-google-translate` dataset and is aimed at Taiwanese-style Traditional Chinese→English. It also notes that long, unsegmented text can hurt results. This makes it a useful next model to compare once its weights can be run through the local CTranslate2 path.

## Accuracy improvements to try first

1. **Fix the recognized source first.** An incorrect transcript will usually produce an incorrect translation regardless of model.
2. **Restore punctuation and split at natural phrase boundaries.** The test input is one long, unpunctuated stream. The Traditional Chinese candidate is specifically intended for single sentences and warns about longer unsegmented input.
3. **Benchmark Taiwanese Traditional Chinese directly.** Convert `agentlans/zhtw-en` to CTranslate2 and run it on real clips. Compare meaning, name preservation, and latency against QuickMT.
4. **Keep beam size at 1–2.** The balanced setting uses 2; a larger search is not needed for this comparison.
5. **Judge translation after checking the source.** No translation model can know whether a word was transcribed correctly.

The app now defaults to QuickMT for Chinese→English, while keeping Marian/OPUS-MT available through `ZH_EN_TRANSLATION_ENGINE=opus-mt`. Speech setup downloads only QuickMT's inference files and excludes its larger training checkpoints.
