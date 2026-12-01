"""Progress of a VAE latent cache directory (see scripts/precompute_video_latents.py).

    python scripts/latent_cache_status.py <cache_dir> [<cache_dir> ...]

Prints done / total samples, the per-rank progress files of the running (or last) precompute, the
rate and ETA they report, and whether meta.json is marked complete.
"""

import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fastwam.datasets.latent_cache import DONE_NAME, META_NAME, PROGRESS_DIR  # noqa: E402


def status(cache_dir: str) -> int:
    meta_path = os.path.join(cache_dir, META_NAME)
    if not os.path.isfile(meta_path):
        print(f"{cache_dir}: no {META_NAME} (not created yet)")
        return 1
    with open(meta_path) as f:
        meta = json.load(f)
    total = int(meta["num_samples"])
    done = int(np.count_nonzero(np.fromfile(os.path.join(cache_dir, DONE_NAME), dtype=np.uint8)))
    size_gb = total * int(np.prod(meta["latent_shape"])) * (2 if "16" in meta["dtype"] else 4) / 1e9
    print(f"{cache_dir}")
    print(f"  encode {meta.get('encode_mode', meta.get('batch_size', '?'))}  latent {meta['latent_shape']} {meta['dtype']}  "
          f"{total} samples ({size_gb:.0f} GB)  gpu {meta.get('env', {}).get('gpu')}")
    print(f"  done {done}/{total} ({100.0 * done / max(total, 1):.2f}%)  complete={meta.get('complete', False)}"
          + (f"  completed_at {meta['completed_at']}" if meta.get("completed_at") else ""))
    now = time.time()
    rates = []
    for path in sorted(glob.glob(os.path.join(cache_dir, PROGRESS_DIR, "rank*.json"))):
        try:
            with open(path) as f:
                p = json.load(f)
        except (OSError, ValueError):
            continue
        age = now - float(p.get("time", now))
        rate = float(p.get("samples_per_sec", 0.0))
        rates.append(rate)
        eta = p.get("eta_min")
        print(f"  {os.path.basename(path):>12}: {p.get('done_in_range', '?')}/{p.get('range_size', '?')} in [{p.get('lo')},{p.get('hi')})  "
              f"{rate:.1f} samples/s  ETA {eta if eta is None else f'{eta:.0f} min'}  (updated {age / 60:.0f} min ago)")
    if rates and done < total:
        agg = sum(rates)
        print(f"  all ranks: {agg:.1f} samples/s -> remaining {total - done} samples ~ {(total - done) / max(agg, 1e-9) / 3600:.1f} h"
              " (if every rank is still running)")
    return 0 if done == total else 2


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(max(status(d) for d in sys.argv[1:]))
