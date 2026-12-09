"""Compatibility definitions for TADBench's official unified pickle format.

The field names follow the public TADBench `data_format.py` / README schema.
Keeping this module at project root also lets Python unpickle objects whose
pickle references `data_format.Span` and `data_format.Trace`.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Any

@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    children_span_list: List['Span']
    start_time: datetime
    duration: float
    service_name: str
    anomaly: int = 0
    status_code: Optional[str] = None
    operation_name: Optional[str] = None
    root_cause: Optional[bool] = None
    latency: Optional[int] = None
    structure: Optional[int] = None
    extra: Optional[dict] = None

@dataclass
class Trace:
    trace_id: str
    root_span: Span
    span_count: int = 0
    anomaly_type: Optional[int] = None
    source: Optional[str] = None
