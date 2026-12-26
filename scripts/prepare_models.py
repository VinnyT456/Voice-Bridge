from __future__ import annotations

import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = Path(os.getenv("VOICE_BRIDGE_DATA_DIR") or ROOT) / "models"
TTS_DIR = MODEL_ROOT / "tts" / "vits-melo-tts-zh_en"
TTS_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2"
STREAMING_STT_DIR = (
    MODEL_ROOT
    / "asr"
    / "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
)
STREAMING_STT_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2"
)
RUSSIAN_STREAMING_STT_DIR = (
    MODEL_ROOT / "asr" / "sherpa-onnx-streaming-t-one-russian-2025-09-08"
)
RUSSIAN_STREAMING_STT_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2"
)
RUSSIAN_TTS_DIR = MODEL_ROOT / "tts" / "vits-piper-ru_RU-ruslan-medium"
RUSSIAN_TTS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-ru_RU-ruslan-medium.tar.bz2"
)
FAST_TTS_DIR = MODEL_ROOT / "tts" / "piper-en-zh"
TTS_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
# Folder, archive name and required files of each fast voice.
FAST_VOICES = (
    ("en", "vits-piper-en_US-ljspeech-medium",
     ("en_US-ljspeech-medium.onnx", "tokens.txt", "espeak-ng-data")),
    ("zh", "vits-piper-zh_CN-chaowen-medium",
     ("zh_CN-chaowen-medium.onnx", "tokens.txt", "lexicon.txt")),
)
STREAMING_STT_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
GIGAAM_DIR = MODEL_ROOT / "asr" / "sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28"
GIGAAM_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28.tar.bz2"
)
GIGAAM_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.onnx")


def staging_path(output_dir: Path) -> Path:
    return output_dir.parent / f".download-{output_dir.name}"


def _install_archive(url: str, archive_root: str, output_dir: Path, required: tuple[str, ...],
                     *, only_required: bool = False) -> None:
    """Unpack beside the destination, then move files in, so a stop never leaves half a file."""
    staging = staging_path(output_dir)
    if staging.exists():
        shutil.rmtree(staging)
    unpacked = staging / "files"
    unpacked.mkdir(parents=True)
    try:
        archive = staging / "model.tar.bz2"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive, "r:bz2") as bundle:
            for member in bundle:
                if only_required and member.name.removeprefix("./") not in {
                    f"{archive_root}/{name}" for name in required
                }:
                    continue
                bundle.extract(member, unpacked, filter="data")
        source = unpacked / archive_root
        missing = [name for name in required if not (source / name).exists()]
        if missing:
            raise RuntimeError("The model archive is missing: " + ", ".join(missing))
        output_dir.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            target = output_dir / item.name
            if item.is_dir() and target.exists():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                os.replace(item, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def prepare_tts() -> None:
    required = ("model.onnx", "lexicon.txt", "tokens.txt")
    if all((TTS_DIR / file).exists() for file in required):
        print(f"TTS model already prepared: {TTS_DIR}")
        return
    print("Downloading the English/Chinese voice…")
    _install_archive(TTS_URL, TTS_DIR.name, TTS_DIR, required)
    print(f"TTS model ready: {TTS_DIR}")


def prepare_fast_tts(output_dir: Path = FAST_TTS_DIR) -> None:
    """Download the light English and Chinese Piper voices."""
    output_dir = Path(output_dir)
    for folder, name, required in FAST_VOICES:
        target = output_dir / folder
        if all((target / file).exists() for file in required):
            print(f"Fast voice already prepared: {target}")
            continue
        print(f"Downloading the fast voice {name}…")
        _install_archive(TTS_RELEASE + name + ".tar.bz2", name, target, required)
    print(f"Fast voices ready: {output_dir}")


def prepare_streaming_stt(output_dir: Path = STREAMING_STT_DIR) -> None:
    output_dir = Path(output_dir)
    if all((output_dir / name).is_file() for name in STREAMING_STT_FILES):
        print(f"Streaming speech model already prepared: {output_dir}")
        return
    print("Downloading the streaming English/Chinese speech model…")
    _install_archive(STREAMING_STT_URL, STREAMING_STT_DIR.name, output_dir, STREAMING_STT_FILES,
                     only_required=True)
    print(f"Streaming speech model ready: {output_dir}")


def prepare_gigaam(output_dir: Path = GIGAAM_DIR) -> None:
    """Download the recognizer used for final English and Russian captions."""
    output_dir = Path(output_dir)
    if all((output_dir / name).is_file() for name in GIGAAM_FILES):
        print(f"Caption model already prepared: {output_dir}")
        return
    print("Downloading the English/Russian caption model…")
    _install_archive(GIGAAM_URL, GIGAAM_DIR.name, output_dir, GIGAAM_FILES, only_required=True)
    print(f"Caption model ready: {output_dir}")


def prepare_russian_streaming_stt(
    output_dir: Path = RUSSIAN_STREAMING_STT_DIR,
) -> None:
    """Download the small streaming Russian CTC recognizer."""
    output_dir = Path(output_dir)
    required = ("model.onnx", "tokens.txt")
    if all((output_dir / name).is_file() for name in required):
        print(f"Russian streaming speech model already prepared: {output_dir}")
        return
    print("Downloading the Russian live speech model…")
    _install_archive(RUSSIAN_STREAMING_STT_URL, RUSSIAN_STREAMING_STT_DIR.name, output_dir, required,
                     only_required=True)
    print(f"Russian streaming speech model ready: {output_dir}")


def prepare_russian_tts(output_dir: Path = RUSSIAN_TTS_DIR) -> None:
    """Download the Russian Piper voice and its phonemizer data."""
    output_dir = Path(output_dir)
    required = ("ru_RU-ruslan-medium.onnx", "tokens.txt", "espeak-ng-data")
    if all((output_dir / name).exists() for name in required):
        print(f"Russian speech voice already prepared: {output_dir}")
        return
    print("Downloading the Russian spoken voice…")
    _install_archive(RUSSIAN_TTS_URL, RUSSIAN_TTS_DIR.name, output_dir, required)
    print(f"Russian spoken voice ready: {output_dir}")


def prepare_translation_pair(repo_id: str, output_dir: Path) -> None:
    required_files = (
        "model.bin",
        "config.json",
        "source.spm",
        "target.spm",
        "vocab.json",
    )
    if all((output_dir / filename).exists() for filename in required_files):
        print(f"Translation model already prepared: {output_dir}")
        return
    try:
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import MarianTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Install the local model and conversion dependencies with "
            "`uv sync --extra local-cpu --extra convert` first."
        ) from exc

    # The repository also holds TensorFlow, Flax and Rust copies of the same weights.
    source_dir = Path(snapshot_download(
        repo_id=repo_id, ignore_patterns=["*.h5", "*.msgpack", "*.ot"],
    ))
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Converting {repo_id} to CTranslate2 int8. "
        "The initial conversion can take a few minutes..."
    )
    converter = ctranslate2.converters.TransformersConverter(str(source_dir))
    converter.convert(str(output_dir), quantization="int8", force=True)
    tokenizer = MarianTokenizer.from_pretrained(str(source_dir), local_files_only=True)
    tokenizer.save_pretrained(str(output_dir))
    generation_config = source_dir / "generation_config.json"
    if generation_config.exists():
        shutil.copy2(generation_config, output_dir / generation_config.name)
    if not all((output_dir / filename).exists() for filename in required_files):
        raise RuntimeError(f"Model conversion did not produce all required files in {output_dir}.")
    print(f"Translation model ready: {output_dir}")


def prepare_quickmt_translation(
    repo_id: str = "quickmt/quickmt-zh-en",
    output_dir: Path = MODEL_ROOT / "quickmt" / "zh-en-ct2",
) -> None:
    """Download only QuickMT's CTranslate2 inference model and SentencePiece files."""
    output_dir = Path(output_dir)
    required_files = (
        "model.bin",
        "config.json",
        "src.spm.model",
        "tgt.spm.model",
        "source_vocabulary.json",
        "target_vocabulary.json",
    )
    if all((output_dir / filename).is_file() for filename in required_files):
        print(f"QuickMT translation model already prepared: {output_dir}")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "Install the model download dependency with "
            "`uv sync --extra convert` first."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} inference files; training checkpoints are excluded…")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(output_dir),
        allow_patterns=list(required_files),
    )
    missing = [name for name in required_files if not (output_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            "QuickMT download is missing: " + ", ".join(missing)
        )
    print(f"QuickMT translation model ready: {output_dir}")


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from app.config import settings

    prepare_tts()
    prepare_fast_tts()
    prepare_streaming_stt(settings.streaming_stt_model_dir)
    prepare_gigaam(settings.gigaam_model_dir)
    prepare_translation_pair(settings.en_zh_id, settings.en_zh_dir)
    if settings.zh_en_engine == "quickmt":
        prepare_quickmt_translation(settings.quickmt_zh_en_id, settings.quickmt_zh_en_dir)
    else:
        prepare_translation_pair(settings.zh_en_id, settings.zh_en_dir)
    print("All local model files are prepared.")


if __name__ == "__main__":
    main()
