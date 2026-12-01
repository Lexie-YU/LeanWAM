"""VAE-latent cache: every training sample encoded ONCE, ALONE, by the frozen VAE
(`LeanWAM.encode_video_latents_per_sample`: batch 1, plain eager encode), stored per data config and read back
by `RobotVideoDataset` instead of decoding the video and running the VAE in the training step.

Why per sample: the batched encode is deterministic but cuDNN gives the samples in the last slot(s) of a batch
different last-bit results (measured: batch 16 -> slot 15 differs, batch 8 -> slots 5, 6, 7 differ), so a
sample has no unique "batched" latent. Encoding each sample alone makes the latent a fixed function of the
sample: independent of batch size, position, batch-mates, process and node (same GPU model / software).
`scripts/verify_video_latent_cache.py` and the in-training `latent_cache_audit` option check the cache against
fresh per-sample encodes with `torch.equal`. One cache serves every per-GPU batch size.

Layout of a cache directory
  meta.json    settings the cache was built with (fingerprint of the data config, batch size, latent
               shape/dtype, environment) and `complete` (true once every sample is written)
  latents.bin  num_samples fixed-size records; record i holds the latents of dataset index i
  done.u8      one byte per sample, 1 = record written (progress / resume of the precompute)
  progress/    per-rank progress files of the precompute (monitoring only)
"""

from __future__ import annotations

import json
import os
import platform
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

META_NAME = "meta.json"
DATA_NAME = "latents.bin"
DONE_NAME = "done.u8"
PROGRESS_DIR = "progress"
FORMAT_VERSION = 2
ENCODE_MODE = "per_sample"  # LeanWAM.encode_video_latents_per_sample

_DTYPES = {
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
}
_ENV_KEYS = ("torch", "cuda", "cudnn", "gpu")


def dtype_from_str(name: str) -> torch.dtype:
    if name not in _DTYPES:
        raise ValueError(f"Unsupported latent dtype {name!r}; expected one of {sorted(_DTYPES)}")
    return _DTYPES[name]


def env_info(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Software / hardware that determines the VAE encoder's floating-point results."""
    gpu = None
    if torch.cuda.is_available():
        try:
            idx = device.index if (device is not None and device.type == "cuda" and device.index is not None) else torch.cuda.current_device()
            gpu = torch.cuda.get_device_name(idx)
        except Exception:  # noqa: BLE001 - CUDA present but unusable in this process
            gpu = None
    cudnn = None
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        cudnn = None
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": cudnn,
        "gpu": gpu,
        "python": platform.python_version(),
    }


def compare_env(expected: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """Human-readable list of mismatches between the cache's environment and the current one.
    A side that reports no GPU (CPU-only process) is not compared on the GPU model."""
    problems = []
    for key in _ENV_KEYS:
        a, b = expected.get(key), current.get(key)
        if key == "gpu" and (a is None or b is None):
            continue
        if a != b:
            problems.append(f"{key}: cache {a!r} vs now {b!r}")
    return problems


def compare_fingerprint(expected: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    problems = []
    for key in sorted(set(expected) | set(current)):
        a, b = expected.get(key, "<missing>"), current.get(key, "<missing>")
        if _normalize(a) != _normalize(b):
            problems.append(f"{key}: cache {a!r} vs now {b!r}")
    return problems


def _normalize(value):
    if isinstance(value, tuple):
        return [_normalize(v) for v in value]
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    return value


def record_numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def record_bytes(shape: Sequence[int], dtype: torch.dtype) -> int:
    return record_numel(shape) * torch.empty((), dtype=dtype).element_size()


def load_meta(cache_dir: str) -> Dict[str, Any]:
    path = os.path.join(cache_dir, META_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Latent cache meta not found: {path}")
    with open(path) as f:
        return json.load(f)


def save_meta(cache_dir: str, meta: Dict[str, Any]) -> None:
    path = os.path.join(cache_dir, META_NAME)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def done_mask(cache_dir: str, start: int = 0, count: Optional[int] = None) -> np.ndarray:
    path = os.path.join(cache_dir, DONE_NAME)
    kwargs = {} if count is None else {"count": int(count)}
    return np.fromfile(path, dtype=np.uint8, offset=int(start), **kwargs)


class LatentCacheReader:
    """Random access to the records of a complete cache (used inside DataLoader workers)."""

    def __init__(
        self,
        cache_dir: str,
        fingerprint: Optional[Dict[str, Any]] = None,
        num_samples: Optional[int] = None,
        env_check: str = "error",
        require_complete: bool = True,
    ):
        self.cache_dir = str(cache_dir)
        self.meta = load_meta(self.cache_dir)
        if int(self.meta.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(
                f"Latent cache {self.cache_dir}: format_version {self.meta.get('format_version')} != {FORMAT_VERSION} "
                "(built by an older precompute; rebuild it with scripts/precompute_video_latents.py)"
            )
        self.shape = tuple(int(s) for s in self.meta["latent_shape"])
        self.dtype = dtype_from_str(self.meta["dtype"])
        self.num_samples = int(self.meta["num_samples"])
        self.encode_mode = str(self.meta.get("encode_mode", ""))
        self.record_bytes = record_bytes(self.shape, self.dtype)
        self.data_path = os.path.join(self.cache_dir, DATA_NAME)

        problems: List[str] = []
        if require_complete and not bool(self.meta.get("complete", False)):
            problems.append("the cache is not complete (precompute still running or interrupted; re-run scripts/precompute_video_latents.py)")
        if self.encode_mode != ENCODE_MODE:
            problems.append(f"encode_mode {self.encode_mode!r} != {ENCODE_MODE!r}")
        if num_samples is not None and int(num_samples) != self.num_samples:
            problems.append(f"num_samples: cache {self.num_samples} vs dataset {int(num_samples)}")
        if fingerprint is not None:
            problems += compare_fingerprint(self.meta.get("fingerprint", {}), fingerprint)
        if not os.path.isfile(self.data_path):
            problems.append(f"missing {self.data_path}")
        else:
            expected_size = self.num_samples * self.record_bytes
            actual = os.path.getsize(self.data_path)
            if actual != expected_size:
                problems.append(f"{DATA_NAME} size {actual} != num_samples * record_bytes = {expected_size}")
        env_check = str(env_check).lower()
        if env_check not in ("error", "warn", "off"):
            raise ValueError(f"latent_cache_env_check must be error|warn|off, got {env_check!r}")
        self.env_problems = compare_env(self.meta.get("env", {}), env_info()) if env_check != "off" else []
        if env_check == "error":
            problems += [f"environment {p} (set latent_cache_env_check=warn to override)" for p in self.env_problems]
        if problems:
            raise ValueError(f"Latent cache {self.cache_dir} cannot be used:\n  - " + "\n  - ".join(problems))
        self._fd = None
        self._fd_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fd"] = None
        state["_fd_pid"] = None
        return state

    def _ensure_open(self):
        pid = os.getpid()
        if self._fd is None or self._fd_pid != pid:  # (re)open per process: fds must not be shared across forks
            self._fd = os.open(self.data_path, os.O_RDONLY)
            self._fd_pid = pid

    def read(self, idx: int) -> torch.Tensor:
        idx = int(idx)
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"latent cache index {idx} out of range [0, {self.num_samples})")
        self._ensure_open()
        buf = bytearray(self.record_bytes)
        view, offset, got = memoryview(buf), idx * self.record_bytes, 0
        while got < self.record_bytes:
            chunk = os.pread(self._fd, self.record_bytes - got, offset + got)
            if not chunk:
                raise IOError(f"short read at record {idx} of {self.data_path}")
            view[got:got + len(chunk)] = chunk
            got += len(chunk)
        return torch.frombuffer(buf, dtype=self.dtype).reshape(self.shape)

    def close(self):
        if self._fd is not None and self._fd_pid == os.getpid():
            os.close(self._fd)
        self._fd = None
        self._fd_pid = None


class LatentCacheWriter:
    """Writes records / done flags; several processes may write disjoint index ranges of the same files."""

    def __init__(self, cache_dir: str):
        self.cache_dir = str(cache_dir)
        self.meta = load_meta(self.cache_dir)
        self.shape = tuple(int(s) for s in self.meta["latent_shape"])
        self.dtype = dtype_from_str(self.meta["dtype"])
        self.num_samples = int(self.meta["num_samples"])
        self.record_bytes = record_bytes(self.shape, self.dtype)
        self.data_path = os.path.join(self.cache_dir, DATA_NAME)
        self.done_path = os.path.join(self.cache_dir, DONE_NAME)
        self._fd = os.open(self.data_path, os.O_RDWR)
        self._done_fd = os.open(self.done_path, os.O_RDWR)

    @staticmethod
    def create(cache_dir: str, meta: Dict[str, Any]) -> None:
        """Preallocate the files (sparse) and write meta.json with complete=false. No-op if present."""
        os.makedirs(os.path.join(cache_dir, PROGRESS_DIR), exist_ok=True)
        shape = tuple(int(s) for s in meta["latent_shape"])
        num_samples = int(meta["num_samples"])
        rec = record_bytes(shape, dtype_from_str(meta["dtype"]))
        data_path = os.path.join(cache_dir, DATA_NAME)
        done_path = os.path.join(cache_dir, DONE_NAME)
        if not os.path.exists(data_path):
            with open(data_path, "wb") as f:
                f.truncate(num_samples * rec)
        if not os.path.exists(done_path):
            with open(done_path, "wb") as f:
                f.truncate(num_samples)
        if not os.path.exists(os.path.join(cache_dir, META_NAME)):
            meta = dict(meta)
            meta.setdefault("format_version", FORMAT_VERSION)
            meta.setdefault("created_at", time.strftime("%Y-%m-%d %H:%M:%S"))
            meta.setdefault("complete", False)
            save_meta(cache_dir, meta)

    def write(self, indices: Sequence[int], latents: torch.Tensor) -> None:
        """latents: [len(indices), *shape] on CPU, dtype == cache dtype. Consecutive indices -> one pwrite."""
        if latents.dtype != self.dtype:
            raise TypeError(f"latents dtype {latents.dtype} != cache dtype {self.dtype}")
        if tuple(latents.shape[1:]) != self.shape or latents.shape[0] != len(indices):
            raise ValueError(f"latents shape {tuple(latents.shape)} does not match {len(indices)} x {self.shape}")
        latents = latents.contiguous()
        raw = latents.view(torch.uint8).numpy()  # reinterpret, no conversion
        n = len(indices)
        start = 0
        while start < n:
            end = start + 1
            while end < n and int(indices[end]) == int(indices[end - 1]) + 1:
                end += 1
            payload = raw[start:end].tobytes()
            self._pwrite(self._fd, payload, int(indices[start]) * self.record_bytes)
            start = end

    def mark_done(self, indices: Sequence[int]) -> None:
        n = len(indices)
        start = 0
        while start < n:
            end = start + 1
            while end < n and int(indices[end]) == int(indices[end - 1]) + 1:
                end += 1
            self._pwrite(self._done_fd, b"\x01" * (end - start), int(indices[start]))
            start = end

    @staticmethod
    def _pwrite(fd: int, payload: bytes, offset: int) -> None:
        view = memoryview(payload)
        written = 0
        while written < len(view):
            written += os.pwrite(fd, view[written:], offset + written)

    def flush(self) -> None:
        os.fsync(self._fd)
        os.fsync(self._done_fd)

    def close(self) -> None:
        for fd in (self._fd, self._done_fd):
            if fd is not None:
                os.close(fd)
        self._fd = self._done_fd = None

    def write_progress(self, rank: int, payload: Dict[str, Any]) -> None:
        path = os.path.join(self.cache_dir, PROGRESS_DIR, f"rank{rank}.json")
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=1, default=str)
        os.replace(tmp, path)


def finalize_if_complete(cache_dir: str) -> bool:
    """Set complete=true in meta.json when every done flag is set. Returns the completeness."""
    mask = done_mask(cache_dir)
    meta = load_meta(cache_dir)
    missing = int(mask.size - int(np.count_nonzero(mask)))
    if mask.size != int(meta["num_samples"]) or missing:
        return False
    if not meta.get("complete", False):
        meta["complete"] = True
        meta["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_meta(cache_dir, meta)
    return True
