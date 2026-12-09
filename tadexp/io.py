from __future__ import annotations

import pickle
import tarfile
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, Optional

from .paths import dataset_path
from .schema import (
    BOTH,
    LATENCY,
    NORMAL,
    STRUCTURE,
    SpanRecord,
    TraceRecord,
    normalize_parent,
    to_epoch_seconds,
)

ProgressFn = Optional[Callable[[str], None]]


class _GenericObject:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])
        else:
            self.__dict__["_pickle_state"] = state


_GENERIC_CACHE: dict[tuple[str, str], type] = {}


class CompatUnpickler(pickle.Unpickler):
    """Fallback for pickles whose original dataset-specific class module is absent."""

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError, ImportError):
            key = (module, name)
            if key not in _GENERIC_CACHE:
                _GENERIC_CACHE[key] = type(name, (_GenericObject,), {"__module__": __name__})
            return _GENERIC_CACHE[key]


def _pickle_load(f: BinaryIO):
    pos = None
    try:
        pos = f.tell()
        return pickle.load(f)
    except (ModuleNotFoundError, AttributeError, ImportError):
        if pos is not None:
            f.seek(pos)
        return CompatUnpickler(f).load()


def _flatten_payload(obj: Any) -> Iterator[Any]:
    # Official TADBench uniform files are lists of Trace objects. These extra
    # cases make the loader tolerant to wrapped exports.
    if obj is None:
        return
    if hasattr(obj, "root_span") and hasattr(obj, "trace_id"):
        yield obj
        return
    if isinstance(obj, dict):
        if "root_span" in obj and "trace_id" in obj:
            yield obj
        else:
            for v in obj.values():
                yield from _flatten_payload(v)
        return
    if isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _flatten_payload(v)
        return


def _get(obj: Any, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _walk_span_tree(root: Any) -> list[Any]:
    """Breadth-first traversal without the O(n) list.pop(0) penalty."""
    if root is None:
        return []
    q = deque([root])
    out = []
    seen_obj = set()
    seen_ids = set()
    while q:
        s = q.popleft()
        oid = id(s)
        sid = str(_get(s, "span_id", oid))
        if oid in seen_obj or sid in seen_ids:
            continue
        seen_obj.add(oid)
        seen_ids.add(sid)
        out.append(s)
        ch = _get(s, "children_span_list", []) or []
        q.extend(ch)
    return out


def _infer_file_type(name: str) -> Optional[int]:
    n = name.lower()
    if "both" in n and ("abnormal" in n or "anomal" in n):
        return BOTH
    if ("struct" in n or "structure" in n) and ("abnormal" in n or "anomal" in n):
        return STRUCTURE
    if "latency" in n and ("abnormal" in n or "anomal" in n):
        return LATENCY
    # check abnormal before normal because "abnormal" contains "normal"
    if "abnormal" in n or "anomaly" in n or "anomalous" in n:
        return None
    if "normal" in n:
        return NORMAL
    return None


def normalize_trace(obj: Any, source_file: str = "") -> TraceRecord:
    trace_id = str(_get(obj, "trace_id", ""))
    root = _get(obj, "root_span")
    spans_raw = _walk_span_tree(root)
    spans: list[SpanRecord] = []
    for s in spans_raw:
        spans.append(
            SpanRecord(
                trace_id=str(_get(s, "trace_id", trace_id)),
                span_id=str(_get(s, "span_id", "")),
                parent_span_id=normalize_parent(_get(s, "parent_span_id")),
                start_time=to_epoch_seconds(_get(s, "start_time")),
                duration=float(_get(s, "duration", 0.0) or 0.0),
                service_name=str(
                    _get(s, "service_name", "<unknown-service>") or "<unknown-service>"
                ),
                anomaly=int(_get(s, "anomaly", 0) or 0),
                status_code=None
                if _get(s, "status_code") is None
                else str(_get(s, "status_code")),
                operation_name=None
                if _get(s, "operation_name") is None
                else str(_get(s, "operation_name")),
                latency=_get(s, "latency"),
                structure=_get(s, "structure"),
                extra=_get(s, "extra"),
            )
        )
    at = _get(obj, "anomaly_type")
    if at is None:
        at = _infer_file_type(source_file)
    source = _get(obj, "source")
    return TraceRecord(
        trace_id=trace_id,
        spans=tuple(spans),
        anomaly_type=at,
        source=None if source is None else str(source),
        source_file=source_file,
    )


def discover_dataset_sources(data_root: Path, dataset: str) -> dict[str, list]:
    p = dataset_path(data_root, dataset)
    files: list[Path] = []
    archives: list[Path] = []
    parts: list[Path] = []
    roots = [p] if p.exists() else []
    if p.is_file():
        roots = [p]
    for root in roots:
        if root.is_file():
            if root.name.endswith((".tar.gz", ".tgz", ".tar")):
                archives.append(root)
            elif root.suffix in {".pkl", ".pickle"}:
                files.append(root)
            continue
        files.extend(sorted(root.rglob("*.pkl")))
        files.extend(sorted(root.rglob("*.pickle")))
        archives.extend(sorted(root.rglob("*.tar.gz")))
        archives.extend(sorted(root.rglob("*.tgz")))
        archives.extend(sorted(root.rglob("*.tar")))
        parts.extend(sorted(root.glob(f"{dataset}_part_*")))
    return {"pickles": files, "archives": archives, "parts": parts, "path": [p]}



# The TADBench release publishes two overlapping views of the SAME examples:
# normal.pkl = train_normal.pkl + test_normal.pkl, and
# abnormal.pkl = only_*_abnormal.pkl + both_abnormal.pkl.
# Never load both aggregate and its components.
_NORMAL_AGGREGATE = "normal.pkl"
_NORMAL_PARTS = ("train_normal.pkl", "test_normal.pkl")
_ABNORMAL_AGGREGATE = "abnormal.pkl"
_ABNORMAL_PARTS = (
    "only_latency_abnormal.pkl", "only_structure_abnormal.pkl", "both_abnormal.pkl"
)
_KNOWN_DATASETS = {"GAIA", "TrainTicket", "AIOps2020", "AIOps2022", "AIOps2023"}


def _choose_nonoverlapping_sources(items, dataset: str, *, name=lambda x: x.name):
    """Pick one *complete* release view for each label class, never both.

    An unknown, alternative export (e.g., Synth/uniform.pkl) is accepted only
    when NO TADBench standard file is present. Ambiguous backup copies are errors.
    """
    by_name = {}
    for obj in items:
        key = Path(name(obj)).name.lower()
        if key in by_name:
            raise ValueError(
                f"Ambiguous duplicate pickle basename {key!r} in {dataset}: "
                f"{by_name[key]!s} and {obj!s}. Clean up nested duplicate exports first."
            )
        by_name[key] = obj
    known = {_NORMAL_AGGREGATE, *_NORMAL_PARTS, _ABNORMAL_AGGREGATE, *_ABNORMAL_PARTS}
    present = set(by_name)
    if not (present & known):
        if dataset in _KNOWN_DATASETS and items:
            raise ValueError(f"{dataset}: non-standard pickle files {sorted(present)}; cannot infer label split safely")
        if len(items) != 1:
            raise ValueError(f"{dataset}: expected one standalone pickle export, found {sorted(present)}")
        return list(items), [], "single_export"
    extra = present - known
    if extra:
        raise ValueError(f"{dataset}: unexpected .pkl files alongside TADBench release: {sorted(extra)}")
    selected = []
    if _NORMAL_AGGREGATE in present:
        selected.append(_NORMAL_AGGREGATE)
    else:
        chosen_normal = [x for x in _NORMAL_PARTS if x in present]
        if len(chosen_normal) != 2:
            raise ValueError(f"{dataset}: no normal.pkl and incomplete train/test normal partition: {chosen_normal}")
        selected += chosen_normal
    if _ABNORMAL_AGGREGATE in present:
        selected.append(_ABNORMAL_AGGREGATE)
    else:
        parts = [x for x in _ABNORMAL_PARTS if x in present]
        if not parts:
            raise ValueError(f"{dataset}: missing abnormal.pkl and its abnormal subtype files")
        # For official datasets, a missing subtype may be genuinely empty; the
        # release can omit empty subtype files (AIOps2020). Keep the available ones.
        selected += parts
    # Require both classes even for known datasets; partial datasets are not
    # valid for these experiments.
    skipped = [by_name[x] for x in sorted(present - set(selected))]
    return [by_name[x] for x in selected], skipped, "aggregate_preferred"


def resolve_dataset_inputs(data_root: Path, dataset: str) -> dict:
    """Authoritative loader plan for ALL commands (including the raw data audit)."""
    src = discover_dataset_sources(data_root, dataset)
    if src["pickles"]:
        selected, skipped, rule = _choose_nonoverlapping_sources(src["pickles"], dataset)
        return {**src, "selected_pickles": selected, "skipped_pickles": skipped,
                "selected_archives": [], "archive_members": {}, "selection_rule": rule}
    if src["archives"]:
        if len(src["archives"]) != 1:
            raise ValueError(f"{dataset}: multiple archives found; extract a single archive first to avoid overlap")
        ap = src["archives"][0]
        with tarfile.open(ap, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".pkl", ".pickle"))]
            selected, skipped, rule = _choose_nonoverlapping_sources(members, dataset, name=lambda m: m.name)
        return {**src, "selected_pickles": [], "skipped_pickles": [],
                "selected_archives": [ap], "archive_members": {str(ap): [m.name for m in selected]},
                "skipped_archive_members": {str(ap): [m.name for m in skipped]},
                "selection_rule": rule}
    return {**src, "selected_pickles": [], "skipped_pickles": [],
            "selected_archives": [], "archive_members": {}, "selection_rule": "missing"}


def dataset_selection_manifest(data_root: Path, dataset: str) -> dict:
    src = resolve_dataset_inputs(data_root, dataset)
    return {
        "dataset": dataset,
        "rule": src["selection_rule"],
        "selected_pickles": [str(p) for p in src["selected_pickles"]],
        "skipped_overlapping_pickles": [str(p) for p in src["skipped_pickles"]],
        "selected_archives": [str(p) for p in src["selected_archives"]],
        "selected_archive_members": src["archive_members"],
        "skipped_overlapping_archive_members": src.get("skipped_archive_members", {}),
        "identity_check": "require_unique_nonempty_trace_id",
    }


def validate_unique_trace_ids(traces) -> dict:
    """Fail closed on missing/duplicated IDs before any train/test split."""
    ids = set()
    types = Counter()
    for i, t in enumerate(traces):
        tid = str(t.trace_id).strip() if t.trace_id is not None else ""
        if not tid or tid.lower() in {"none", "nan"}:
            raise ValueError(f"Trace at index {i} has missing trace_id; cannot guarantee disjoint splits")
        if tid in ids:
            raise ValueError(f"Duplicate trace_id {tid!r} in normalized dataset at index {i}; refusing to run experiment")
        ids.add(tid)
        types[int(t.inferred_anomaly_type)] += 1
    return {"n_traces": len(ids), "n_unique_trace_ids": len(ids),
            "duplicate_trace_ids": 0, "anomaly_type_counts": dict(sorted(types.items()))}


def assert_disjoint_trace_ids(*groups) -> None:
    """Assert disjoint reference/calibration/test/heldout groups."""
    seen = set()
    for gi, group in enumerate(groups):
        ids = [t.trace_id for t in group]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Group {gi}: duplicate trace_id inside split")
        collision = seen.intersection(ids)
        if collision:
            raise ValueError(f"Leakage between split groups at group {gi}: {next(iter(collision))!r}")
        seen.update(ids)

def _emit(progress: ProgressFn, message: str) -> None:
    if progress is not None:
        progress(message)


def _iter_payload_traces(
    payload: Any,
    source_name: str,
    *,
    progress: ProgressFn,
    progress_every: int,
    global_count: int,
    max_traces: Optional[int],
) -> Iterator[TraceRecord]:
    source_count = 0
    for obj in _flatten_payload(payload):
        tr = normalize_trace(obj, source_name)
        if not tr.spans:
            continue
        source_count += 1
        global_count += 1
        yield tr
        if progress_every > 0 and source_count % progress_every == 0:
            _emit(
                progress,
                f"    normalized {source_count:,} traces from this source "
                f"({global_count:,} total)",
            )
        if max_traces is not None and global_count >= max_traces:
            return


def validate_source_label(source_name: str, anomaly_type: int) -> None:
    """Release filename/Trace.anomaly_type agreement; never silently relabel."""
    basename = Path(source_name.split("!")[-1]).name.lower()
    expected = {
        "normal.pkl": {NORMAL},
        "train_normal.pkl": {NORMAL},
        "test_normal.pkl": {NORMAL},
        "only_latency_abnormal.pkl": {LATENCY},
        "only_structure_abnormal.pkl": {STRUCTURE},
        "both_abnormal.pkl": {BOTH},
        "abnormal.pkl": {LATENCY, STRUCTURE, BOTH},
    }.get(basename)
    if expected is not None and int(anomaly_type) not in expected:
        raise ValueError(
            f"Label/file contradiction in {source_name}: anomaly_type={anomaly_type}, "
            f"expected one of {sorted(expected)}. Refusing to mix mislabeled data."
        )


def _require_new_trace_id(trace: TraceRecord, seen_ids: set[str]) -> None:
    tid = trace.trace_id.strip() if trace.trace_id else ""
    if not tid or tid.lower() in {"none", "nan"}:
        raise ValueError(f"Missing trace_id in {trace.source_file}; refusing unverified release")
    if tid in seen_ids:
        raise ValueError(
            f"Duplicate trace_id {tid!r} while loading {trace.source_file}. "
            "Possible overlapping pickle files or duplicated records; no experiment was run."
        )
    validate_source_label(trace.source_file or "", trace.inferred_anomaly_type)
    seen_ids.add(tid)


def iter_dataset_traces(
    data_root: Path,
    dataset: str,
    max_traces: Optional[int] = None,
    *,
    progress: ProgressFn = None,
    progress_every: int = 10_000,
) -> Iterator[TraceRecord]:
    """
    Yield normalized traces one source file at a time.

    Important: an ordinary pickle containing one large Python list still has to be
    fully deserialized by pickle.load before individual traces can be yielded.
    The per-source progress messages make that unavoidable wait visible, while
    only one raw pickle payload is retained at a time.
    """
    src = resolve_dataset_inputs(data_root, dataset)
    if not src["selected_pickles"] and not src["selected_archives"]:
        if src["parts"]:
            raise FileNotFoundError(
                f"Only split archive parts were found for {dataset} under {src['path'][0]}. "
                f"Join the official parts to the complete {dataset}.tar.gz archive first."
            )
        raise FileNotFoundError(
            f"No .pkl/.pickle or tar archive found for dataset {dataset} under {src['path'][0]}."
        )

    produced = 0
    seen_trace_ids: set[str] = set()

    if src["selected_pickles"]:
        total = len(src["selected_pickles"])
        _emit(progress, f"[{dataset}] selected: {[p.name for p in src['selected_pickles']]}; skipped redundant: {[p.name for p in src['skipped_pickles']]}")
        for idx, fp in enumerate(src["selected_pickles"], start=1):
            size_mib = fp.stat().st_size / (1024**2)
            _emit(
                progress,
                f"[{idx}/{total}] loading {fp.name} ({size_mib:.1f} MiB) with pickle.load ...",
            )
            t0 = time.perf_counter()
            with fp.open("rb") as f:
                payload = _pickle_load(f)
            _emit(progress, f"    pickle.load done in {time.perf_counter() - t0:.1f}s; normalizing traces ...")

            before = produced
            for tr in _iter_payload_traces(
                payload,
                str(fp),
                progress=progress,
                progress_every=progress_every,
                global_count=produced,
                max_traces=max_traces,
            ):
                _require_new_trace_id(tr, seen_trace_ids)
                produced += 1
                yield tr
                if max_traces is not None and produced >= max_traces:
                    _emit(progress, f"    reached --max-traces={max_traces:,}; stopping early")
                    del payload
                    return
            del payload
            _emit(progress, f"    source done: {produced - before:,} traces; total {produced:,}")
        return

    # Archive path: used only when extracted pickle files are not present.
    n_archives = len(src["selected_archives"])
    for aidx, ap in enumerate(src["selected_archives"], start=1):
        _emit(progress, f"[archive {aidx}/{n_archives}] opening {ap.name} ...")
        with tarfile.open(ap, "r:*") as tf:
            # Use the same source order as the extracted pickle files.
            members = [tf.getmember(name) for name in src["archive_members"][str(ap)]]
            for midx, member in enumerate(members, start=1):
                _emit(
                    progress,
                    f"    [{midx}/{len(members)}] loading {member.name} from archive with pickle.load ...",
                )
                t0 = time.perf_counter()
                ef = tf.extractfile(member)
                if ef is None:
                    raise ValueError(f"Cannot read regular archive member {member.name!r}")
                with ef:
                    payload = _pickle_load(ef)
                _emit(progress, f"        pickle.load done in {time.perf_counter() - t0:.1f}s; normalizing traces ...")
                source_name = f"{ap}!{member.name}"
                before = produced
                for tr in _iter_payload_traces(
                    payload,
                    source_name,
                    progress=progress,
                    progress_every=progress_every,
                    global_count=produced,
                    max_traces=max_traces,
                ):
                    _require_new_trace_id(tr, seen_trace_ids)
                    produced += 1
                    yield tr
                    if max_traces is not None and produced >= max_traces:
                        _emit(progress, f"        reached --max-traces={max_traces:,}; stopping early")
                        del payload
                        return
                del payload
                _emit(progress, f"        source done: {produced - before:,} traces; total {produced:,}")
