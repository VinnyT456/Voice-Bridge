"""Download and prepare the configured local translation models."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Prepare English-to-Chinese and the selected Chinese-to-English model."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from app.config import settings
    from scripts.prepare_models import prepare_quickmt_translation, prepare_translation_pair

    print("Preparing English → Chinese translation model...")
    prepare_translation_pair(settings.en_zh_id, settings.en_zh_dir)

    print(f"Preparing Chinese → English translation model ({settings.zh_en_engine})...")
    if settings.zh_en_engine == "quickmt":
        prepare_quickmt_translation(settings.quickmt_zh_en_id, settings.quickmt_zh_en_dir)
    else:
        prepare_translation_pair(settings.zh_en_id, settings.zh_en_dir)

    print("The configured translation models are ready for local inference.")


if __name__ == "__main__":
    main()
