"""Explicit resource monitoring (MLflow replacement for WandB "System" panels).

CPU / RAM come from psutil for *this process*; GPU utilisation and VRAM come from NVML
(device-wide) and ``torch.cuda`` (this process). GPU utilisation is averaged by a light
background sampler because NVML only exposes a short-window instantaneous value.
"""
from __future__ import annotations

import threading
import time

import psutil

try:
    import pynvml  # provided by nvidia-ml-py

    pynvml.nvmlInit()
    _NVML = True
except Exception:  # no NVIDIA driver / library
    _NVML = False


class ResourceMonitor:
    def __init__(self, device: str = "cpu", gpu_index: int = 0, track_gpu: bool | None = None, interval: float = 0.25):
        self.proc = psutil.Process()
        self.device = str(device)
        self.track_gpu = _NVML if track_gpu is None else (track_gpu and _NVML)
        self.interval = interval
        self._gpu_samples: list[float] = []
        self._gpu_mem: list[float] = []
        self._stop = threading.Event()
        self._thread = None
        self.history: list[dict] = []
        if self.track_gpu:
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)

    # background GPU sampler -------------------------------------------------
    def start(self) -> "ResourceMonitor":
        if self.track_gpu and self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                u = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                m = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                self._gpu_samples.append(float(u.gpu))
                self._gpu_mem.append(m.used / 2**20)
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    # snapshots -----------------------------------------------------------------
    def snapshot(self, step: int | None = None) -> dict:
        """Averages since the previous snapshot."""
        s = {
            "sys/process_cpu_percent": self.proc.cpu_percent(None),  # 100 = one full logical core
            "sys/system_cpu_percent": psutil.cpu_percent(None),
            "sys/process_ram_mb": self.proc.memory_info().rss / 2**20,
            "sys/system_ram_percent": psutil.virtual_memory().percent,
        }
        if self.track_gpu:
            g, m = self._gpu_samples, self._gpu_mem
            if not g:
                try:
                    g = [float(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)]
                    m = [pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20]
                except Exception:
                    g, m = [], []
            if g:
                s["sys/gpu_util_percent"] = sum(g) / len(g)
                s["sys/gpu_mem_used_mb"] = max(m)
            self._gpu_samples, self._gpu_mem = [], []
        if self.device.startswith("cuda"):
            import torch

            s["sys/torch_cuda_alloc_mb"] = torch.cuda.memory_allocated() / 2**20
            s["sys/torch_cuda_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
        if step is not None:
            s["step"] = int(step)
        self.history.append(s)
        return s

    def summary(self) -> dict:
        """Mean (and max where meaningful) over all snapshots."""
        if not self.history:
            return {}
        keys = {k for h in self.history for k in h if k != "step"}
        out = {}
        for k in sorted(keys):
            vals = [h[k] for h in self.history if k in h]
            out[k + "_mean"] = sum(vals) / len(vals)
            out[k + "_max"] = max(vals)
        return out
