"""Regenerate the original Section 4.3 cohort export in source-record order."""
import json
from pathlib import Path

from reproduce_main import read_dataset
from tadexp.io import iter_dataset_traces


def prepare_cohort(data_root, dataset, config, output):
    destination = output / dataset
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "cohort_manifest.json"
    if manifest.exists():
        return
    train, val, test, registry, _ = read_dataset(data_root, dataset, config)
    ids = {row.trace_id: key for key, rows in (("train", train), ("cal_A", val), ("test", test))
           for row in rows}
    counts = {"train": len(train), "cal_A": len(val), "cal_B": len(val), "test": len(test)}
    del train, val, test, registry
    paths = {key: destination / f"{key}.jsonl.tmp" for key in ("train", "cal_A", "test")}
    handles = {key: path.open("w", encoding="utf8") for key, path in paths.items()}
    try:
        for trace in iter_dataset_traces(data_root, dataset):
            key = ids.pop(trace.trace_id, None)
            if key is None:
                continue
            spans = [
                {
                    "span_id": span.span_id, "parent_span_id": span.parent_span_id,
                    "operation_label": span.op_label, "service_name": span.service_name,
                    "operation_name": span.operation_name, "start_time": span.start_time,
                    "duration": span.duration, "status_code": span.status_code,
                }
                for span in trace.spans
            ]
            from tadexp.joint_protocol import metainfo
            meta = metainfo(trace, dataset)
            record = {"trace_id": meta.trace_id, "entry": meta.entry, "time": meta.time,
                      "y_type": meta.y_type, "n_spans": len(spans), "spans": spans}
            handles[key].write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if ids:
            raise ValueError(f"{dataset}: missing {len(ids)} traces in cohort export")
    finally:
        for handle in handles.values():
            handle.close()
    for key, path in paths.items():
        path.replace(destination / f"{key}.jsonl")
    manifest.write_text(json.dumps({"dataset": dataset, "counts": counts}, indent=2), encoding="utf8")
