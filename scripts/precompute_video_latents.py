"""Precompute the VAE latents of every training sample: the cache training reads instead of decoding video and
running the VAE encoder in the step.

Each dataset index i is decoded through the training data pipeline and encoded ALONE by the frozen VAE
(`LeanWAM.encode_video_latents_per_sample`: batch 1, plain eager encode, model dtype) - the standard
"pre-encode once" practice. Encoding alone makes the latent a fixed function of the sample: the batched
encode of the original training step is deterministic but cuDNN gives the last slot(s) of a batch different
last-bit results, so a sample has no unique batched latent. One cache therefore serves every per-GPU batch
size; GPU model / torch / CUDA / cuDNN are recorded in meta.json and checked when training opens the cache.

    torchrun --standalone --nproc_per_node=4 scripts/precompute_video_latents.py \
        task=libero_leanwam_2cam224_1e-4 +PRECOMPUTE.out=<cache_root>/libero_2cam224

The task only selects the data config: one cache serves every task that uses the same data config.

Options (+PRECOMPUTE.<key>=<value>):
    out           cache directory (required; created)
    num_workers   DataLoader workers per rank (default 8; use 4 if the node is short of cores)
    loader_batch  samples per DataLoader batch (decode throughput only, default 16; does not affect the latents)
    flush_every   fsync the records + update done flags / progress every N batches (default 20)
    limit         only the first `limit` dataset indices (tests; the cache stays incomplete)
    autocast      off (default) | bf16: wrap the encode in torch.autocast (training under DeepSpeed uses none)

Resumable: re-run the same command (with any number of GPUs); samples already written (done.u8) are skipped
and the index ranges are re-split over the ranks. meta.json gets complete=true once every sample is written.
Progress: python scripts/latent_cache_status.py <dir>. Validation: scripts/verify_video_latent_cache.py and
a short training run with data.train.latent_cache_audit=true.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time

import hydra
import numpy as np
import torch
import torch.distributed as dist
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from fastwam.datasets.latent_cache import (
    ENCODE_MODE,
    FORMAT_VERSION,
    LatentCacheWriter,
    compare_env,
    compare_fingerprint,
    done_mask,
    env_info,
    finalize_if_complete,
    load_meta,
)
from fastwam.runtime import _mixed_precision_to_model_dtype, _normalize_mixed_precision
from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)


def _init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, int(os.environ.get("LOCAL_RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    return True, dist.get_rank(), dist.get_world_size(), local_rank


def _barrier(distributed: bool):
    if distributed:
        dist.barrier()


class _IndexedSubset(Dataset):
    """Yields (requested dataset index, sample) so the writer can check which index was actually loaded."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        return idx, self.dataset[idx]


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    opts = OmegaConf.merge(
        OmegaConf.create({"out": None, "num_workers": 8, "loader_batch": 16, "flush_every": 20, "limit": None, "autocast": "off"}),
        cfg.get("PRECOMPUTE", {}),
    )
    if not opts.out:
        raise SystemExit("usage: ... scripts/precompute_video_latents.py task=<task> +PRECOMPUTE.out=<cache dir>")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (the cache must come from the GPU encode the training step uses).")
    distributed, rank, world, local_rank = _init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    setup_logging(log_level=logging.INFO, is_main_process=rank == 0)
    out = os.path.abspath(str(opts.out))
    if rank == 0:
        os.makedirs(out, exist_ok=True)
    _barrier(distributed)
    misc.register_work_dir(out)  # LIBERO writes dataset_stats.json into the work dir while building the dataset

    loader_batch = int(opts.loader_batch)
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    autocast_mode = str(opts.autocast).lower()
    if autocast_mode not in ("off", "bf16"):
        raise SystemExit(f"+PRECOMPUTE.autocast must be off|bf16, got {autocast_mode!r}")

    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
    model.eval()
    # latents depend on the video only: no text-embedding cache needed (and no fallback samples if a prompt file is missing)
    dataset = instantiate(cfg.data.train, latent_cache_dir=None, latent_cache_audit=False, use_text_embed_cache=False)
    num_samples = len(dataset)
    limit = None if opts.limit in (None, "null", "") else int(opts.limit)
    num_target = num_samples if limit is None else min(num_samples, limit)
    temporal = int(model.vae.temporal_downsample_factor)
    spatial = int(model.vae.upsampling_factor)
    latent_shape = [
        int(model.vae.model.z_dim),
        (len(dataset.video_sample_indices) - 1) // temporal + 1,
        int(dataset.video_size[0]) // spatial,
        int(dataset.video_size[1]) // spatial,
    ]
    fingerprint = dataset.latent_cache_fingerprint()
    env = env_info(device)
    meta = {
        "format_version": FORMAT_VERSION,
        "encode_mode": ENCODE_MODE,
        "num_samples": num_samples,
        "latent_shape": latent_shape,
        "dtype": str(model_dtype),
        "mixed_precision": mixed_precision,
        "autocast": autocast_mode,
        "fingerprint": fingerprint,
        "env": env,
        "model_id": str(cfg.model.get("model_id", "")),
        "task": str(HydraConfig.get().runtime.choices.get("task", "")),
        "command": " ".join(sys.argv),
        "complete": False,
    }
    if rank == 0:
        logger.info("model + dataset ready in %.0f s: %d samples, latent %s %s, env %s",
                    time.perf_counter() - t0, num_samples, latent_shape, model_dtype, env)
        if os.path.isfile(os.path.join(out, "meta.json")):
            old = load_meta(out)
            problems = compare_fingerprint(old.get("fingerprint", {}), fingerprint)
            for key in ("format_version", "encode_mode", "num_samples", "latent_shape", "dtype", "autocast"):
                if old.get(key) != meta[key]:
                    problems.append(f"{key}: existing cache {old.get(key)!r} vs now {meta[key]!r}")
            problems += [f"env {p}" for p in compare_env(old.get("env", {}), env)]
            if problems:
                raise SystemExit(f"{out} holds a cache built with different settings; refusing to continue it:\n  - " + "\n  - ".join(problems))
            logger.info("resuming existing cache %s (complete=%s)", out, old.get("complete"))
        else:
            LatentCacheWriter.create(out, meta)
            logger.info("created cache files in %s", out)
    _barrier(distributed)
    writer = LatentCacheWriter(out)

    # contiguous index range per rank (video files of one episode stay in the page cache of one worker)
    chunk = math.ceil(num_target / world)
    lo, hi = rank * chunk, min(num_target, (rank + 1) * chunk)
    todo = (lo + np.flatnonzero(done_mask(out, lo, hi - lo) == 0)).tolist() if hi > lo else []
    logger.info("rank %d/%d: indices [%d, %d), %d to encode, %d already done", rank, world, lo, hi, len(todo), (hi - lo) - len(todo))

    written = 0
    mismatched = 0
    if todo:
        loader = DataLoader(
            _IndexedSubset(dataset, todo),
            batch_size=loader_batch,
            shuffle=False,
            num_workers=int(opts.num_workers),
            pin_memory=True,
            drop_last=False,
        )
        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if autocast_mode == "bf16" else torch.autocast(device_type="cuda", enabled=False)
        pending = []
        t_start = t_last = time.perf_counter()
        n_last = 0
        for b, (req_idx, batch) in enumerate(loader):
            video = batch["video"]
            with torch.no_grad(), autocast_ctx:
                latents = model.encode_video_latents_per_sample(video)
            if b == 0:
                if list(latents.shape[1:]) != latent_shape or latents.dtype != model_dtype:
                    raise RuntimeError(f"latent shape/dtype {tuple(latents.shape)} {latents.dtype} != meta {latent_shape} {model_dtype}")
            latents_cpu = latents.cpu()
            req = req_idx.tolist()
            got = batch["sample_idx"].tolist()
            keep = [j for j in range(len(req)) if req[j] == got[j]]
            if len(keep) != len(req):
                bad = [(req[j], got[j]) for j in range(len(req)) if req[j] != got[j]]
                mismatched += len(bad)
                logger.warning("rank %d: dataset returned a fallback sample for %s (requested, got); left undone", rank, bad[:4])
            if keep:
                writer.write([req[j] for j in keep], latents_cpu[keep])
                pending += [req[j] for j in keep]
                written += len(keep)
            if (b + 1) % int(opts.flush_every) == 0 or (b + 1) == len(loader):
                writer.flush()
                writer.mark_done(pending)
                writer.flush()
                pending = []
                now = time.perf_counter()
                rate_recent = (written - n_last) / max(now - t_last, 1e-9)
                rate_total = written / max(now - t_start, 1e-9)
                remaining = len(todo) - written
                writer.write_progress(rank, {
                    "time": time.time(), "lo": lo, "hi": hi, "range_size": hi - lo,
                    "done_in_range": (hi - lo) - len(todo) + written, "written_this_run": written,
                    "samples_per_sec": rate_recent, "samples_per_sec_total": rate_total,
                    "eta_min": remaining / max(rate_recent, 1e-9) / 60.0, "mismatched": mismatched,
                })
                if rank == 0 or (b + 1) % (10 * int(opts.flush_every)) == 0:
                    logger.info("rank %d: %d/%d written, %.1f samples/s (recent) %.1f (avg), ETA %.0f min",
                                rank, written, len(todo), rate_recent, rate_total, remaining / max(rate_recent, 1e-9) / 60.0)
                t_last, n_last = now, written
    writer.flush()
    writer.close()
    logger.info("rank %d: finished, %d written, %d mismatched in %.0f min", rank, written, mismatched, (time.perf_counter() - t0) / 60.0)
    _barrier(distributed)
    if rank == 0:
        complete = finalize_if_complete(out)
        total_done = int(np.count_nonzero(done_mask(out)))
        if complete:
            logger.info("CACHE COMPLETE: %s (%d samples). Use data.train.latent_cache_dir=%s (any per-GPU batch size).", out, total_done, out)
        else:
            logger.warning("cache NOT complete: %d/%d samples done (limit=%s). Re-run the same command to continue.", total_done, num_samples, limit)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
