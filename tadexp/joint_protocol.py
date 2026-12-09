"""Native entry identities and trace time used by the frozen FINE protocol."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .schema import normalize_parent

NATIVE = {'AIOps2020':'service','GAIA':'service','TrainTicket':'service_operation','AIOps2022':'service_operation'}

def _entry_key(trace, granularity: str) -> str:
    """Canonical root-entry identity; identical to the audited original helper."""
    by_id = {s.span_id: s for s in trace.spans}
    roots = []
    for span in trace.spans:
        parent = normalize_parent(span.parent_span_id)
        if parent is None or parent not in by_id or parent == span.span_id:
            roots.append(span)
    if not roots:
        return "<malformed-no-root>"
    def label(span):
        svc = str(span.service_name or "<unknown-service>")
        if granularity == "service":
            return svc
        if granularity == "service_operation":
            op = span.operation_name
            return svc if op in (None, "", "nan") else f"{svc}/{op}"
        raise ValueError(f"Unsupported identity granularity: {granularity}")
    return "||".join(sorted({label(span) for span in roots}))


def _trace_time(trace) -> float | None:
    times = [float(s.start_time) for s in trace.spans if s.start_time is not None]
    valid = [t for t in times if math.isfinite(t)]
    return min(valid) if valid else None


@dataclass(frozen=True, slots=True)
class Meta:
    trace_id: str
    entry: str
    time: float
    y_type: int
    source_file: str


def metainfo(tr,dataset):
    t=_trace_time(tr)
    if t is None:return None
    return Meta(tr.trace_id,_entry_key(tr,NATIVE[dataset]),float(t),int(tr.inferred_anomaly_type),str(tr.source_file or ''))
