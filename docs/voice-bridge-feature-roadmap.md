# Voice Bridge feature roadmap

This roadmap focuses on practical additions to the current local speech pipeline. Voice Bridge already has live captions, English/Chinese and English/Russian directions, microphone and computer-audio input, model preparation, replay, and optional virtual-microphone output. The ideas below build on those capabilities while keeping speech processing on the user's device.

## Implemented features

| Feature | Status | Behavior |
| --- | --- | --- |
| **Pipeline timing and health panel** | Implemented | Shows recent recognition, translation, speech generation, and playback times, queue wait, and dropped phrases. Samples are bounded and stay in memory; no speech content is stored. |
| **Personal glossary** | Implemented | Add up to 100 local term pairs for English, Chinese, and Russian. English and Russian match whole terms; Chinese matches the literal term within a phrase. Matched terms keep the chosen wording, while surrounding text is translated separately. The glossary can be switched off. |
| **Audio input feedback** | Implemented | Live microphone listening shows an input-level meter, so users can confirm audio is reaching the app before relying on the transcript. |
| **Response style** | Implemented | Fastest, Balanced, and More accurate presets set recognition search width, translation search width, and end-of-speech pause. Manual tuning switches the selector to Custom. |
| **Caption readability** | Implemented | Choose standard or large text and comfortable or compact spacing. Preferences are remembered locally and applied in the main and menu bar transcript views. |
| **Optional caption export** | Implemented | Save the current in-memory session to a text file in Downloads only after choosing Save captions. Clear removes the in-memory export content. |
| **Recovery actions** | Existing and retained | Speech setup already offers a retry action, and microphone/computer-audio errors point to the relevant permission or device check. |
| **Microphone choice** | Implemented | Pick the input device, with recovery when it is unplugged. |
| **Mute and stop speaking** | Implemented | Mute the microphone with a button or global shortcut, and cut off translated speech. |
| **Backlog limit** | Implemented | When translation falls behind, the oldest waiting phrases are skipped and counted. |

## Later ideas

- **Auto-play incoming translations:** speak them without pressing Play voice.
- **Per-app capture:** transcribe only the call app, not game or music audio.
- **Two-way call mode:** send your translated voice and caption the other side at the same time.
- **Setup wizard:** check the virtual microphone with a test tone.
- **Backend recovery:** detect a busy port and restart the local service if it stops.
- **Remember the virtual microphone by name**, since device numbers change.
- **Original voice fallback:** pass your own audio to the virtual microphone when translation fails.
- **Windows virtual microphone:** support devices with separate input and output endpoints, such as VB-Cable.
- **Discord bot:** per-speaker captions. A larger, separate integration.

- **More granular audio levels:** let users adjust original and translated audio separately after validating the current playback controls.
- **Additional language packs:** add another language only when matching recognition, translation, and speech models are available and their download size and licenses are clear. Russian support remains on QuickMT; do not advertise other languages as ready when only translation is supported.
- **Compact overlay mode:** offer a separate compact caption overlay if the current text-size and density controls are not enough.

## Suggested order

1. Timing and health measurements are in place to guide optimization.
2. Input feedback and recovery guidance are available before and during a listening session.
3. Glossary and response-style controls are ready for real-world phrase comparison in both directions.
4. Caption readability and explicit export are implemented; broader language support remains gated on the full model set and license review.

## Product guardrails

- Keep speech recognition, translation, and speech generation local by default.
- Keep raw audio and transcript history in memory only unless the user explicitly exports it.
- Explain model downloads, size, language coverage, and license before adding a model pack.
- Use plain names such as **Quick**, **Balanced**, and **More context** instead of exposing model jargon in the main flow.
- Make optional controls discoverable without making the default screen harder to use.
