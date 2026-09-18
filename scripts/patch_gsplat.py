"""Apply the pinned upstream CUDA event API fix without changing uv's cached inode."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

REVISION = "28e794ca44a4c25ffc39175370c5ee7b38bfcc36"
ORIGINAL_SHA256 = "a9e9082c062e1e39828fa81cd42dfacdf07f5d11ec90a59431957cbc5223ecbb"
REPLACEMENTS = (
    (
        "cudaEventCreate(&events[device_id], cudaEventDisableTiming)",
        "cudaEventCreateWithFlags(&events[device_id], cudaEventDisableTiming)",
    ),
    (
        "cudaEventCreate(&merge_event, cudaEventDisableTiming)",
        "cudaEventCreateWithFlags(&merge_event, cudaEventDisableTiming)",
    ),
)


def main():
    dist = importlib.metadata.distribution("gsplat")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != REVISION:
        raise RuntimeError("gsplat revision changed: review the CUDA event patch before applying")
    path = Path(dist.locate_file("gsplat/cuda/csrc/Utils.cpp"))
    content = path.read_text()
    original = content
    for before, after in REPLACEMENTS:
        original = original.replace(after, before)
    if hashlib.sha256(original.encode()).hexdigest() != ORIGINAL_SHA256:
        raise RuntimeError(f"Unexpected gsplat Utils.cpp contents: {path}")
    updated = original
    for before, after in REPLACEMENTS:
        updated = updated.replace(before, after)
    if updated != content:
        temporary = path.with_suffix(".cpp.geosungs-tmp")
        temporary.write_text(updated)
        temporary.replace(path)  # uv may hardlink installed files into its global cache.
        print("Applied gsplat CUDA event creation patch (2 call sites)")


if __name__ == "__main__":
    main()
