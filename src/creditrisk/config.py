import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    raw: Path
    processed: Path
    models: Path
    results: Path

    @classmethod
    def build(cls, data_dir=None, work_dir=None):
        work = work_dir or os.environ.get("CREDIT_RISK_WORK_DIR")
        raw = Path(data_dir) if data_dir else ROOT / "data" / "raw"
        if work:
            work = Path(work)
            return cls(raw, work / "processed", work / "models", work / "results")
        return cls(raw, ROOT / "data" / "processed", ROOT / "models", ROOT / "docs" / "results")


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
