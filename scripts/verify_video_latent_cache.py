"""Check a VAE latent cache against fresh per-sample encodes, bit for bit.

Random dataset indices (plus the first/last frames of random episodes, where padding and clamped timestamps
kick in) are decoded again through the training data pipeline, encoded with the reference
`LeanWAM.encode_video_latents_per_sample` (each sample alone), and compared with torch.equal to the cached
record. Run it on a different node than the precompute if you can: a pass then also covers node independence.

    python scripts/verify_video_latent_cache.py task=libero_leanwam_2cam224_1e-4 \
        +VERIFY.cache=<dir>/libero_2cam224 +VERIFY.samples=2048

Options (+VERIFY.<key>=<value>): cache (required), samples (default 1024), edge_episodes (default 32),
seed (default 0), num_workers (default 8), autocast (off|bf16, must match the precompute; default off),
env_check (error|warn|off, default error). Exit code 0 = PASS (every sample identical), 1 = FAIL.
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
from torch.utils.data import DataLoader, Dataset

from fastwam.datasets.latent_cache import LatentCacheReader, done_mask
from fastwam.runtime import _mixed_precision_to_model_dtype, _normalize_mixed_precision
from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)


class _IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        return idx, self.dataset[idx]


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    opts = OmegaConf.merge(
        OmegaConf.create({"cache": None, "samples": 1024, "edge_episodes": 32, "seed": 0, "num_workers": 8,
                          "autocast": "off", "env_check": "error", "work_dir": None}),
        cfg.get("VERIFY", {}),
    )
    if not opts.cache:
        raise SystemExit("usage: ... scripts/verify_video_latent_cache.py task=<task> batch_size=<N> +VERIFY.cache=<cache dir>")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (the cache must be compared with the GPU encode the training step uses).")
    setup_logging(log_level=logging.INFO, is_main_process=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    work_dir = str(opts.work_dir) if opts.work_dir else os.path.join(str(opts.cache), "verify_work")
    misc.register_work_dir(work_dir)

    batch_size = int(cfg.batch_size)
    model_dtype = _mixed_precision_to_model_dtype(_normalize_mixed_precision(cfg.mixed_precision))
    t0 = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
    model.eval()
    dataset = instantiate(cfg.data.train, latent_cache_dir=None, latent_cache_audit=False, use_text_embed_cache=False)
    reader = LatentCacheReader(
        str(opts.cache), fingerprint=dataset.latent_cache_fingerprint(), num_samples=len(dataset),
        env_check=str(opts.env_check), require_complete=False,
    )
    for p in reader.env_problems:
        logger.warning("environment differs from the cache: %s", p)
    if str(reader.meta.get("autocast", "off")) != str(opts.autocast).lower():
        raise SystemExit(f"cache was built with autocast={reader.meta.get('autocast')} but +VERIFY.autocast={opts.autocast}")
    done = done_mask(str(opts.cache))
    done_idx = np.flatnonzero(done)
    logger.info("model + dataset ready in %.0f s; cache %s: %d/%d samples done, complete=%s",
                time.perf_counter() - t0, opts.cache, done_idx.size, len(dataset), reader.meta.get("complete"))
    if done_idx.size == 0:
        raise SystemExit("nothing to verify: the cache has no finished samples")

    rng = random.Random(int(opts.seed))
    done_set = set(done_idx.tolist()) if done_idx.size < len(dataset) else None
    picks = [int(done_idx[rng.randrange(done_idx.size)]) for _ in range(int(opts.samples))]
    edges = dataset.lerobot_dataset.episode_data_index
    n_eps = len(edges["to"])
    for k in rng.sample(range(n_eps), min(int(opts.edge_episodes), n_eps)):
        s, e = int(edges["from"][k]), int(edges["to"][k])
        for idx in (s, min(s + 1, e - 1), max(s, e - 2), e - 1):
            if done_set is None or idx in done_set:
                picks.append(idx)
    rng.shuffle(picks)
    loader = DataLoader(_IndexedSubset(dataset, picks), batch_size=batch_size, shuffle=False,
                        num_workers=int(opts.num_workers), pin_memory=True, drop_last=False)
    autocast_ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if str(opts.autocast).lower() == "bf16"
                    else torch.autocast(device_type="cuda", enabled=False))

    checked = failures = skipped = 0
    worst = 0.0
    t_enc = 0.0
    for b, (req_idx, batch) in enumerate(loader):
        video = batch["video"]
        t1 = time.perf_counter()
        with torch.no_grad(), autocast_ctx:
            fresh = model.encode_video_latents_per_sample(video).cpu()
        t_enc += time.perf_counter() - t1
        req, got = req_idx.tolist(), batch["sample_idx"].tolist()
        for j in range(fresh.shape[0]):
            if req[j] != got[j]:
                skipped += 1
                logger.warning("index %d: dataset returned fallback sample %d, skipped", req[j], got[j])
                continue
            cached = reader.read(req[j])
            checked += 1
            if fresh[j].shape != cached.shape or fresh[j].dtype != cached.dtype or not torch.equal(fresh[j], cached):
                failures += 1
                diff = (fresh[j].float() - cached.float()).abs()
                worst = max(worst, float(diff.max()))
                if failures <= 10:
                    logger.error("MISMATCH idx=%d: %d/%d elements differ, max |diff| %.3e",
                                 req[j], int((diff > 0).sum()), diff.numel(), float(diff.max()))
        if (b + 1) % 10 == 0 or (b + 1) == len(loader):
            logger.info("progress %d/%d batches, %d checked, %d mismatches", b + 1, len(loader), checked, failures)
    verdict = "PASS" if failures == 0 and checked > 0 else "FAIL"
    print(f"VERIFY {verdict}: {checked - failures}/{checked} samples bit-identical to the cache "
          f"({skipped} skipped, max |diff| {worst:.3e}, per-sample encode {1e3 * t_enc / max(checked + skipped, 1):.1f} ms/sample)",
          flush=True)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
