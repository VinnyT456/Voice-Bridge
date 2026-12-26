# Benchmarks

## Translation and voice speed

Measured on an Apple M2 Pro that was busy with other programs, so compare the two sides rather than reading the numbers as absolute. The old and new app ran one after the other with voice output on.

| Full app, end of speech to | Before | After |
| --- | --- | --- |
| Finished caption, 8 short phrases sent one at a time, two runs | 2.8–3.1 s | 0.6–1.3 s |
| Translated voice ready, same runs | 2.8–3.1 s | 0.8–1.6 s |
| Finished caption, 9 phrases back to back | 3.3 s | 0.6 s |
| Translated voice ready, same run | 3.3 s | 0.9 s |

- Captions are now sent before their voice is generated, and a phrase frees its worker while the voice is made.
- QuickMT translation uses greedy search. On MPS, median time for 40 short sentences went from 691 to 193 ms (Chinese to English), 469 to 185 ms (English to Russian) and 553 to 151 ms (Russian to English), with chrF changes of -0.7, -0.6 and +0.1. English to Chinese keeps the configured width: greedy took 276 ms against 738 ms but scored 28.0 against 30.8.
- Piper voices, 30 sentences each: median generation 0.7 s against 4.8 s for Melo in English and 1.1 s against 6.2 s in Chinese. Words or characters the app's recognizers got wrong when transcribing the output: 4.8% against 25.8% in English, 6.0% against 8.7% in Chinese. The int8 Piper files were slower than the full ones on this processor.

## Accuracy, latency and noise

`scripts/benchmark_accuracy.py` measures error rate, caption latency and false captions on the [FLEURS](https://huggingface.co/datasets/google/fleurs) test splits (CC BY 4.0). Download `test.tsv` and `audio/test.tar.gz` for `en_us`, `cmn_hans_cn` and `ru_ru` into folders with those names under `<data>`, then run

```sh
uv run --extra desktop --extra local-cpu python scripts/benchmark_accuracy.py asr --data <data> --engines whisper,gigaam,sensevoice,streaming
uv run --extra desktop --extra local-cpu python scripts/benchmark_accuracy.py live --data <data> --split held
uv run --extra desktop --extra local-cpu python scripts/benchmark_accuracy.py noise
uv run --extra desktop --extra local-cpu python scripts/benchmark_accuracy.py computer --data <data> --music 8
```

`computer` plays sentences back to back over music, like a video or a call. `--music` is how many decibels the speech is above the music.

Add `--languages ru --direction ru-en` to `live` for Russian. Error rate is word error for English and Russian and character error for Chinese. Tune on the default split and confirm on `--split held`. Compare two versions of the code with `--source-root`, on an otherwise idle computer.

### Recognizers

Word error on separate held-out clips, half with light noise and half with loud music (8 dB). Sentences with digits are left out, because models differ in writing "15" or "fifteen".

| Finished captions | Whisper small | GigaAM v4 | Parakeet v3 |
| --- | --- | --- | --- |
| English (41 clips) | 6.4% | 5.2% | 5.0% |
| Russian (24 clips) | 10.9% | 2.3% | not run |

GigaAM is a third of Parakeet's size and needed about 60% of its time, so the app uses it for both languages. SenseVoice remains the better choice for finished Chinese captions (6.1% character error against 11.2% for X-ASR).

| Text shown while speaking (30 tuning clips, light noise) | Previous Zipformer | X-ASR |
| --- | --- | --- |
| English | 34.4% | 12.4% |
| Chinese | 16.3% | 11.2% |

Search width matters on Apple MPS: CTranslate2 decodes widths 2 and 3 several times slower than width 4. Whisper small took a median of 2.1 s at width 2 and 0.8 s at width 4, with the same accuracy. English to Chinese translation took 0.6 s and 0.15 s.

With these changes, six held-out English clips in a live session went from 7.0% to 4.2% word error, and the median caption delay from 2.1 s to 0.6 s. Four Russian clips went from 6.4 s to 1.2 s at the same 3.4% word error. On 16 synthetic short phrases, both versions got 12 right, and the median final caption went from 1.7 s to 1.1 s. Other programs were running during these tests, so expect some variation.

### Earlier results

The tables below predate those recognizers.

Held-out clips on an Apple M2 Pro, `VAD_SILENCE_MS=300`, translation beam 4, SenseVoice installed. Both versions ran back to back. Read speech with light added noise (30 dB), so treat these as a comparison, not as expected real-world accuracy.

| Live captions, 14 clips per language | Before | After |
| --- | --- | --- |
| English error rate | 8.9% | 8.9% |
| Chinese error rate | 43.0% | 7.2% |
| English caption latency, median | 2.3 s | 2.0 s |
| Chinese caption latency, median | 2.2 s | 0.4 s |

Much of the earlier Chinese error was invented text: the quiet lead-in before speech was often captioned as "Thank you." English latency varies between runs (1.6 to 2.0 s after the change).

Four synthetic 60 second noise clips (two levels of hiss, hum, keyboard clicks) produced 6 false captions before and none after.

### Computer audio

Phrases from computer audio are split differently from microphone phrases, because videos and calls rarely pause. Short phrases wait for a longer pause, and speech that runs into the 12 second limit is cut at a quiet moment. These error rates compare the two ways of splitting the same audio, 14 clips per set with 0.25 s between sentences.

| Set | Before | After |
| --- | --- | --- |
| English, loud music (8 dB) | 14.8% | 7.9% |
| English, loud music, held-out clips | 10.7% | 8.3% |
| English, no music, held-out clips | 9.5% | 7.4% |
| Chinese, loud music | 13.5% | 12.2% |
| Chinese, loud music, held-out clips | 6.4% | 6.6% |

These runs used Whisper small for English and SenseVoice for Chinese. Whisper large-v3-turbo was no more accurate on the English set (14.3% against 13.9% for small over 12 clips), took about twice as long per phrase, and failed once on Apple MPS, so the app does not offer it.

## Short phrases

The benchmark measures time from the last audible sample to the translated caption. It reports final caption latency, exact transcript matches, and silence false positives.

Prepare the local models first. Then run

```sh
uv run --extra desktop --extra local-cpu python scripts/benchmark_short_phrases.py --generate --repeat 3 --uncached-translations
```

For your own recordings, replace `--generate` with `--manifest clips.json`. The manifest is a JSON array with `path` and `text` fields. Paths are relative to the manifest. Use empty text for silence controls.

The uncached option clears the translation cache before each recording. The summary includes median and 95th percentile final latency. Missing final captions count as incorrect.

The short phrase matcher uses references from the Melo voice. Include different speakers and similar sounding phrases when measuring accuracy.
