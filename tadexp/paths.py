from __future__ import annotations
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Required layout:
# parent/
#   data/
#   TADBench_Exp6789/
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent / "data"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"

def resolve_data_root(value: str | os.PathLike | None = None) -> Path:
    """Resolve data root without depending on the current working directory.

    Precedence: explicit argument -> TADBENCH_DATA_ROOT -> sibling ../data.
    """
    raw = value or os.environ.get("TADBENCH_DATA_ROOT")
    return Path(raw).expanduser().resolve() if raw else DEFAULT_DATA_ROOT.resolve()

def resolve_results_root(value: str | os.PathLike | None = None) -> Path:
    return Path(value).expanduser().resolve() if value else DEFAULT_RESULTS_ROOT.resolve()

def dataset_path(data_root: Path, dataset: str) -> Path:
    candidates = [
        data_root / dataset,
        data_root / "Datasets" / dataset,
    ]
    for p in candidates:
        if p.exists():
            return p
    # A single archive can also live directly under data/.
    archive_candidates = [data_root / f"{dataset}.tar.gz", data_root / f"{dataset}.tgz"]
    for p in archive_candidates:
        if p.exists():
            return p
    return candidates[0]
