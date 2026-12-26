# Russian translation model review

Reviewed 2026-11-29. The app needs English↔Russian translation for short live speech, so this review compares direction-specific QuickMT and OPUS-MT checkpoints with the multilingual NLLB-200 distilled 600M model.

## Published comparison

The QuickMT model cards report BLEU, chrF2, and COMET22 on the same 1,012-sentence FLORES200 devtest set. They also report total translation time for that set on an RTX 4070s GPU with batch size 32. The numbers below are copied from the model cards; they are author-reported and do not predict single-sentence CPU latency on this app's target machines.

| Direction | Model | BLEU ↑ | chrF2 ↑ | COMET22 ↑ | FLORES200 time ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| English→Russian | QuickMT | 32.29 | 59.12 | 87.77 | 1.43 s |
| English→Russian | OPUS-MT | 26.59 | 54.91 | 85.26 | 4.37 s |
| English→Russian | NLLB-200 distilled 600M | 28.79 | 56.58 | 87.58 | 26.71 s |
| Russian→English | QuickMT v2 | 34.69 | 62.31 | 85.96 | 1.27 s |
| Russian→English | OPUS-MT | 30.04 | 58.23 | 83.97 | 3.81 s |
| Russian→English | NLLB-200 distilled 600M | 34.59 | 61.26 | 85.88 | 22.07 s |

QuickMT is the best fit for this live pipeline among these candidates: it scores higher than OPUS-MT on all three reported quality metrics in both directions, and has much lower reported batch translation time than NLLB-200 600M. NLLB-200's larger 1.3B variant has slightly higher scores, but its reported inference time is much longer and its license is noncommercial. For Russian→English, QuickMT v2 is close to NLLB 600M on the reported quality scores while being substantially faster in the card's benchmark.

These results are not a local A/B test: the benchmark was run on an RTX 4070s with a batch of 32, and the QuickMT authors report the metrics. Actual latency depends on device, sentence length, beam size, and concurrency. They also measure general written text, not noisy live speech or transcription errors that can come from speech recognition.

## Selected models

- English→Russian: `quickmt/quickmt-en-ru` (185M parameters).
- Russian→English: `quickmt/quickmt-ru-en` v2 (200M parameters).
- Runtime: existing CTranslate2 + SentencePiece translation path, with the same translation beam-size setting and cache as the other directions.

This keeps recognition → translation → speech generation unchanged. Direction-specific Russian recognition and speech output continue to use the existing Russian sherpa-onnx and Piper models.

## License notes

QuickMT's two Russian checkpoints list CC BY 4.0, which requires attribution under its terms. OPUS-MT English→Russian lists Apache-2.0; OPUS-MT Russian→English lists CC BY 4.0. NLLB-200 distilled 600M lists CC BY-NC 4.0, so its noncommercial restriction makes it unsuitable as the app's default. Review the model cards before redistributing weights. The default Russian voice, Piper `ru_RU-ruslan`, is also noncommercial (CC BY-NC-SA 4.0); see [Models and licenses](models.md).

## Sources

- [QuickMT English→Russian model card](https://huggingface.co/quickmt/quickmt-en-ru)
- [QuickMT Russian→English model card](https://huggingface.co/quickmt/quickmt-ru-en)
- [OPUS-MT English→Russian model card](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru)
- [OPUS-MT Russian→English model card](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en)
- [NLLB-200 distilled 600M model card](https://huggingface.co/facebook/nllb-200-distilled-600M)
