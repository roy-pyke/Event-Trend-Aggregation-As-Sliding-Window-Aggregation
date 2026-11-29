"""Compact event-stream files for bench_v2 (format documented in bench/v2_common.hpp).

  "ABXS" | u32 version=1 | u64 count | u32 flags (1: keys, 2: values) | u32 reserved
  u64 ts[count] | char type[count] | u32 key[count] (flags & 1) | f32 value[count] (flags & 2)
"""
import json
import struct

import numpy as np


def write(path, ts, types, keys=None, vals=None, meta=None):
    ts = np.ascontiguousarray(ts, dtype=np.uint64)
    types = np.ascontiguousarray(types, dtype=np.uint8)
    n = len(ts)
    assert len(types) == n
    flags = 0
    if keys is not None:
        keys = np.ascontiguousarray(keys, dtype=np.uint32)
        assert len(keys) == n
        flags |= 1
    if vals is not None:
        vals = np.ascontiguousarray(vals, dtype=np.float32)
        assert len(vals) == n
        flags |= 2
    if n > 1:
        assert np.all(ts[1:] >= ts[:-1]), "timestamps must be non-decreasing"
    with open(path, "wb") as f:
        f.write(b"ABXS")
        f.write(struct.pack("<IQII", 1, n, flags, 0))
        f.write(ts.tobytes())
        f.write(types.tobytes())
        if keys is not None:
            f.write(keys.tobytes())
        if vals is not None:
            f.write(vals.tobytes())
    if meta is not None:
        meta = dict(meta)
        meta["events"] = int(n)
        meta["span"] = int(ts[-1] - ts[0]) if n else 0
        counts = np.bincount(types, minlength=256)
        meta["type_counts"] = {chr(c): int(counts[c]) for c in range(256) if counts[c]}
        if keys is not None:
            meta["keys"] = int(len(np.unique(keys)))
        with open(path[: -len(".bin")] + ".json" if path.endswith(".bin") else path + ".json", "w") as f:
            json.dump(meta, f, indent=1, sort_keys=True)


def read(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"ABXS"
        ver, n, flags, _ = struct.unpack("<IQII", f.read(20))
        assert ver == 1
        ts = np.frombuffer(f.read(8 * n), dtype=np.uint64)
        types = np.frombuffer(f.read(n), dtype=np.uint8)
        keys = np.frombuffer(f.read(4 * n), dtype=np.uint32) if flags & 1 else None
        vals = np.frombuffer(f.read(4 * n), dtype=np.float32) if flags & 2 else None
    return ts, types, keys, vals


def dense_ids(values):
    """Map arbitrary hashable ids to 0..k-1 in order of first appearance."""
    ids = {}
    out = np.empty(len(values), dtype=np.uint32)
    for i, v in enumerate(values):
        j = ids.get(v)
        if j is None:
            j = ids[v] = len(ids)
        out[i] = j
    return out, len(ids)
