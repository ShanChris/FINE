"""Expected partition sizes and TEST identities for the released FINE protocol."""
from __future__ import annotations

import hashlib
import json


# For each dataset: (TRAIN, VAL, TEST) sizes and SHA-256 over the canonical
# TEST tuples (trace_id, entry, anomaly type). These constants carry no scores.
PARTITIONS = {
    "AIOps2020": ((71787, 7977, 39103), "17651e180a09dffb8d23b4bbcd111da09d19a48a8fd475d0586189b9cb999229"),
    "AIOps2022": ((97832, 10875, 54432), "1fcc46e1c2ad45df3c58192451be295c5ce0a38f0b234c11efc4e2f53436d651"),
    "GAIA": ((125810, 13980, 87320), "660ada400fbabb3a48633cd5c7bddcd4bd90c00581af8f330801ffcdab1863c9"),
    "TrainTicket": ((97057, 10792, 71429), "bebaac6a2673daf488376ae4d32266a537e9a063d38aa1d0e86d6cc7038f5662"),
}


def verify_test_cohort(dataset, traces):
    counts, expected = PARTITIONS[dataset]
    identities = sorted((row.trace_id, row.entry, int(row.y)) for row in traces)
    if len(identities) != counts[2] or len({row[0] for row in identities}) != counts[2]:
        raise ValueError(f"{dataset}: expected {counts[2]} unique TEST traces")
    signature = hashlib.sha256()
    for row in identities:
        record = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        signature.update(record.encode("utf8") + b"\n")
    if signature.hexdigest() != expected:
        raise ValueError(f"{dataset}: TEST identities, entries, or labels differ from the released protocol")


def verify_frozen_splits(dataset, train, val, test):
    observed = (len(train), len(val), len(test))
    expected = PARTITIONS[dataset][0]
    if observed != expected:
        raise ValueError(f"{dataset}: TRAIN/VAL/TEST counts {observed}; expected {expected}")
    verify_test_cohort(dataset, test)
