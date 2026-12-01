#!/usr/bin/env python3
"""The model files dropped from the page cache once a model is loaded, and again once unloaded (EVICT_MODEL_PAGES=1;
the Intel laptop, Cortex deploy/gpu/intel.yml). Started in the background by adapter/entrypoint.sh.

On a GPU that shares the system's memory (the integrated Arc) the GPU's copy of the weights is in that memory already;
the memory-mapped file's pages stayed cached beside it - 4.8 GB while gemma-4 was loaded, 5.0 GB after it was unloaded,
counted by Windows as WSL's (measured 2026-12-01 in llamacpp_server, which did this in its serve.sh). Dropping them
changed no load time (15 s evicted or cached) and no answer speed. Pages the server still maps (gemma-4 E4B's per-layer
embeddings, run on the CPU: 2.3 GB) are not dropped - they are the model, not a copy. Direct I/O (--load-mode dio)
cannot do it there: its reads into the GPU's buffers fail (EFAULT) and fall back to slow buffered ones.

The router's state is read from its own GET /models; the files are those the generated preset names. Standard library
only (the image has no pip packages)."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

KEYS = ("model", "mmproj", "spec-draft-model", "model-draft")


def files_of(preset: str) -> list[str]:
    out = []
    for line in open(preset, encoding="utf-8"):
        k, sep, v = line.partition("=")
        if sep and k.strip() in KEYS and v.strip().startswith("/"):
            out.append(v.strip())
    return sorted(set(out))


def drop(paths: list[str]) -> None:
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError as e:
            print(f"[page-cache] {p}: {e}", flush=True)


def states(url: str) -> dict[str, str]:
    with urllib.request.urlopen(f"{url}/models", timeout=5) as r:
        data = json.load(r).get("data") or []
    return {m.get("id"): str((m.get("status") or {}).get("value") or "") for m in data}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--url", required=True, help="the llama-server router, e.g. http://127.0.0.1:8501")
    args = ap.parse_args()
    paths = files_of(args.preset)
    print(f"[page-cache] watching {args.url}; drops {len(paths)} model files when a model is loaded or unloaded", flush=True)
    seen: dict[str, str] = {}
    while True:
        time.sleep(2)
        try:
            now = states(args.url)
        except Exception:  # noqa: BLE001 - the router not up yet, or restarting
            continue
        changed = [m for m, s in now.items() if s in ("loaded", "unloaded") and seen.get(m) != s]
        if changed:
            drop(paths)
            print(f"[page-cache] {', '.join(f'{m} {now[m]}' for m in changed)}: model files dropped from the page cache", flush=True)
        seen.update({m: s for m, s in now.items() if s})


if __name__ == "__main__":
    main()
