"""Download and prepare the local Russian speech models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direction",
        choices=("all", "en-ru", "ru-en"),
        default="all",
        help="Prepare both directions, or only one translation direction.",
    )
    args = parser.parse_args()

    from app.config import settings
    from scripts.prepare_models import (
        prepare_quickmt_translation,
        prepare_russian_streaming_stt,
        prepare_russian_tts,
    )

    if args.direction in {"all", "en-ru"}:
        print("Preparing English → Russian QuickMT translation…")
        prepare_quickmt_translation(
            settings.quickmt_en_ru_id, Path(settings.quickmt_en_ru_dir)
        )
        print("Preparing Russian speech output…")
        prepare_russian_tts(Path(settings.russian_tts_model_dir))

    if args.direction in {"all", "ru-en"}:
        print("Preparing Russian → English QuickMT translation…")
        prepare_quickmt_translation(
            settings.quickmt_ru_en_id, Path(settings.quickmt_ru_en_dir)
        )
        print("Preparing Russian live speech recognition…")
        prepare_russian_streaming_stt(Path(settings.russian_streaming_stt_model_dir))

    print("The selected Russian speech models are ready.")


if __name__ == "__main__":
    main()
