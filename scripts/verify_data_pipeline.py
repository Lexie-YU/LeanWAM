"""Prove that the fast data pipeline yields bit-identical training samples.

Builds the train dataset twice from the same config:
  reference: presample_images=False, video_backend=None   (the original pipeline)
  candidate: presample_images=True,  video_backend=<VERIFY.backend>  (the fast decode path, default pyav_seek:1)
then draws random indices and compares every field of `dataset[idx]` (video, action, proprio, prompt,
pad masks, text context) with torch.equal / ==. RNGs are re-seeded identically before each call so that
the instruction augmentation draws the same numbers. Any difference fails the script (exit code 1).

Example:
    python scripts/verify_data_pipeline.py task=libero_leanwam_2cam224_1e-4 \
        +VERIFY.samples=200 +VERIFY.backend=pyav_seek:1

Options (+VERIFY.<key>=<value>): samples (default 200), backend (default pyav_seek:1), seed (default 0),
stats (optional path of a dataset_stats.json to normalize with; default: the dataset computes its own statistics,
as in training), work_dir (default runs/verify_data_pipeline; the dataset writes dataset_stats.json there).
"""

from __future__ import annotations

import logging
import os
import random
import sys
import time

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()
logger = logging.getLogger(__name__)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _describe(x) -> str:
    if isinstance(x, torch.Tensor):
        return f"Tensor{tuple(x.shape)} {x.dtype}"
    return f"{type(x).__name__}: {x!r}"[:120]


def _compare(ref, cand, path: str, problems: list[str]) -> None:
    if isinstance(ref, torch.Tensor):
        if not isinstance(cand, torch.Tensor):
            problems.append(f"{path}: reference is a Tensor, candidate is {type(cand).__name__}")
        elif ref.dtype != cand.dtype or ref.shape != cand.shape:
            problems.append(f"{path}: {_describe(ref)} vs {_describe(cand)}")
        elif not torch.equal(ref, cand):
            diff = (ref.float() - cand.float()).abs()
            problems.append(
                f"{path}: values differ in {int((diff > 0).sum())}/{diff.numel()} elements, max |diff| {diff.max().item():.3e}"
            )
    elif isinstance(ref, dict):
        if not isinstance(cand, dict) or set(ref) != set(cand):
            problems.append(f"{path}: key sets differ {sorted(ref)} vs {sorted(cand) if isinstance(cand, dict) else type(cand)}")
            return
        for k in ref:
            _compare(ref[k], cand[k], f"{path}.{k}", problems)
    elif isinstance(ref, (list, tuple)):
        if len(ref) != len(cand):
            problems.append(f"{path}: length {len(ref)} vs {len(cand)}")
            return
        for i, (a, b) in enumerate(zip(ref, cand)):
            _compare(a, b, f"{path}[{i}]", problems)
    else:
        if ref != cand:
            problems.append(f"{path}: {_describe(ref)} vs {_describe(cand)}")


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.WARNING)
    opts = OmegaConf.merge(
        OmegaConf.create(
            {"stats": None, "work_dir": "runs/verify_data_pipeline", "samples": 200,
             "backend": "pyav_seek:1", "seed": 0}
        ),
        cfg.get("VERIFY", {}),
    )
    os.makedirs(str(opts.work_dir), exist_ok=True)
    misc.register_work_dir(str(opts.work_dir))
    torch.set_num_threads(1)

    # Without VERIFY.stats the dataset computes (or, for RoboTwin, loads from the data config) its own statistics.
    stats_kw = {} if opts.stats in (None, "null", "") else {"pretrained_norm_stats": str(opts.stats)}
    reference = instantiate(cfg.data.train, presample_images=False, video_backend=None, **stats_kw)
    candidate = instantiate(cfg.data.train, presample_images=True, video_backend=str(opts.backend), **stats_kw)
    n = len(reference)
    if len(candidate) != n:
        print(f"VERIFY FAIL dataset length differs: {n} vs {len(candidate)}")
        sys.exit(1)
    print(f"VERIFY reference presample={reference.lerobot_dataset.presample_images} backend={reference.lerobot_dataset.multi_dataset._datasets[0].video_backend} | "
          f"candidate presample={candidate.lerobot_dataset.presample_images} backend={candidate.lerobot_dataset.multi_dataset._datasets[0].video_backend} | "
          f"{n} samples", flush=True)

    rng = random.Random(int(opts.seed))
    indices = [rng.randrange(n) for _ in range(int(opts.samples))]
    # also hit the episode boundaries, where padding and clamped timestamps kick in
    edges = reference.lerobot_dataset.episode_data_index
    for k in range(min(20, len(edges["to"]))):
        e = int(edges["to"][k]) - 1
        indices += [max(0, e - 1), e, min(n - 1, e + 1)]
    # optional wider edge sweep over random episodes: first frames (seek at t~0) and last frames (end of file)
    num_edge_episodes = min(int(opts.get("edge_episodes", 0)), len(edges["to"]))
    for k in rng.sample(range(len(edges["to"])), num_edge_episodes):
        s, e = int(edges["from"][k]), int(edges["to"][k])
        indices += [s, min(s + 1, e - 1), max(s, e - 2), e - 1]

    failures = 0
    t_ref = t_cand = 0.0
    for i, idx in enumerate(indices):
        seed = (1_000_003 * (idx + 1)) % (2**32 - 1)  # numpy seeds must fit in 32 bits
        _seed_all(seed)
        t0 = time.perf_counter()
        a = reference[idx]
        t_ref += time.perf_counter() - t0
        _seed_all(seed)
        t0 = time.perf_counter()
        b = candidate[idx]
        t_cand += time.perf_counter() - t0
        problems: list[str] = []
        _compare(a, b, "sample", problems)
        if problems:
            failures += 1
            print(f"VERIFY MISMATCH idx={idx}: " + " | ".join(problems[:6]), flush=True)
        if (i + 1) % 50 == 0:
            print(f"VERIFY progress {i + 1}/{len(indices)} mismatches={failures}", flush=True)

    m = len(indices)
    print(f"VERIFY {'PASS' if failures == 0 else 'FAIL'}: {m - failures}/{m} samples bit-identical | "
          f"mean ms/sample reference {1e3 * t_ref / m:.0f}, candidate {1e3 * t_cand / m:.0f} (single thread)", flush=True)
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
