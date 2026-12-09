from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Optional
import hashlib
import math
import numpy as np

NORMAL = 0
LATENCY = 1
STRUCTURE = 2
BOTH = 3
GENERIC_ANOMALY = 4

@dataclass(frozen=True)
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    start_time: Optional[float]
    duration: float
    service_name: str
    anomaly: int = 0
    status_code: Optional[str] = None
    operation_name: Optional[str] = None
    latency: Optional[int] = None
    structure: Optional[int] = None
    extra: Optional[dict] = None

    @property
    def op_label(self) -> str:
        svc = self.service_name or "<unknown-service>"
        op = self.operation_name
        return f"{svc}/{op}" if op not in (None, "", "nan") else svc

@dataclass(frozen=True)
class TraceRecord:
    trace_id: str
    spans: tuple[SpanRecord, ...]
    anomaly_type: Optional[int] = None
    source: Optional[str] = None
    source_file: Optional[str] = None

    @property
    def is_anomaly(self) -> bool:
        if self.anomaly_type is not None:
            return int(self.anomaly_type) != NORMAL
        return any(int(s.anomaly or 0) != 0 for s in self.spans)

    @property
    def inferred_anomaly_type(self) -> int:
        if self.anomaly_type is not None:
            try:
                return int(self.anomaly_type)
            except Exception:
                pass
        has_lat = any(int(s.latency or 0) != 0 for s in self.spans)
        has_struct = any(int(s.structure or 0) != 0 for s in self.spans)
        if has_lat and has_struct:
            return BOTH
        if has_struct:
            return STRUCTURE
        if has_lat:
            return LATENCY
        if any(int(s.anomaly or 0) != 0 for s in self.spans):
            return GENERIC_ANOMALY
        return NORMAL

    @property
    def root_ids(self) -> tuple[str, ...]:
        ids = {s.span_id for s in self.spans}
        roots = []
        for s in self.spans:
            p = normalize_parent(s.parent_span_id)
            if p is None or p not in ids:
                roots.append(s.span_id)
        return tuple(sorted(roots))

    def topology_signature(self) -> str:
        """Order-invariant canonical rooted-forest signature over service/operation labels."""
        by_id = {s.span_id: s for s in self.spans}
        children: dict[str, list[str]] = {s.span_id: [] for s in self.spans}
        roots: list[str] = []
        for s in self.spans:
            p = normalize_parent(s.parent_span_id)
            if p is None or p not in by_id or p == s.span_id:
                roots.append(s.span_id)
            else:
                children[p].append(s.span_id)

        visiting: set[str] = set()
        memo: dict[str, str] = {}
        def canon(sid: str) -> str:
            if sid in memo:
                return memo[sid]
            if sid in visiting:  # malformed cycle: terminate deterministically
                return f"{by_id[sid].op_label}(#cycle)"
            visiting.add(sid)
            cs = sorted(canon(c) for c in children.get(sid, []))
            visiting.remove(sid)
            out = f"{by_id[sid].op_label}({','.join(cs)})"
            memo[sid] = out
            return out

        forest = "||".join(sorted(canon(r) for r in roots))
        # Include any disconnected/cyclic nodes not reached from a root.
        missing = [sid for sid in by_id if sid not in memo]
        if missing:
            forest += "||" + "||".join(sorted(canon(sid) for sid in missing))
        return hashlib.sha1(forest.encode("utf-8", errors="replace")).hexdigest()

    def node_tokens(self) -> tuple[str, ...]:
        return tuple(s.op_label for s in self.spans)

    def edge_tokens(self) -> tuple[str, ...]:
        by_id = {s.span_id: s for s in self.spans}
        out = []
        for s in self.spans:
            p = normalize_parent(s.parent_span_id)
            if p is not None and p in by_id and p != s.span_id:
                out.append(f"{by_id[p].op_label}->{s.op_label}")
        return tuple(out)

    def timing_summary(self) -> np.ndarray:
        d = np.asarray([max(float(s.duration), 0.0) for s in self.spans], dtype=float)
        if d.size == 0:
            return np.zeros(6, dtype=float)
        vals = np.asarray([
            d.sum(), d.mean(), d.std(), np.median(d), np.percentile(d, 95), d.max()
        ], dtype=float)
        return np.log1p(vals)

    def with_spans(self, spans: list[SpanRecord] | tuple[SpanRecord, ...], trace_id: Optional[str] = None) -> 'TraceRecord':
        return replace(self, spans=tuple(spans), trace_id=trace_id or self.trace_id,
                       anomaly_type=NORMAL, source_file=(self.source_file or "") + "|counterfactual")


def normalize_parent(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value)
    if s.strip().lower() in {"", "none", "nan", "null"}:
        return None
    return s


def to_epoch_seconds(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(value)
    except Exception:
        return None
