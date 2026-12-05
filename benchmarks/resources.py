"""Best-effort local resource snapshots. Unsupported fields remain None."""
import ctypes
import shutil
import subprocess
import threading
import time
from typing import Any, Dict
from ctypes import wintypes


def _windows_memory() -> Dict[str, Any]:
    if not hasattr(ctypes, "windll"):
        return {"process_rss_bytes": None, "system_available_ram_bytes": None}
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    result = {"process_rss_bytes": None, "system_available_ram_bytes": None}
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        get_handle = ctypes.windll.kernel32.GetCurrentProcess
        get_handle.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        if get_info(get_handle(), ctypes.byref(counters), counters.cb):
            result["process_rss_bytes"] = int(counters.WorkingSetSize)
    except Exception:
        pass
    try:
        state = MEMORYSTATUSEX()
        state.dwLength = ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            result["system_available_ram_bytes"] = int(state.ullAvailPhys)
    except Exception:
        pass
    return result


def local_resource_snapshot(*, include_gpu: bool = True) -> Dict[str, Any]:
    values = _windows_memory()
    values["process_rss_scope"] = "benchmark Python process working set"
    values["model_memory_scope"] = "Ollama model resident memory; separate from benchmark process RSS"
    values["cpu_usage_percent"] = None
    values["gpu_usage_percent"] = None
    values["gpu_memory_used_bytes"] = None
    nvidia_smi = shutil.which("nvidia-smi") if include_gpu else None
    if nvidia_smi:
        try:
            raw = subprocess.check_output([nvidia_smi, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], timeout=2, text=True).strip().splitlines()[0]
            usage, memory_mib = [part.strip() for part in raw.split(",", 1)]
            values["gpu_usage_percent"] = float(usage)
            values["gpu_memory_used_bytes"] = int(float(memory_mib) * 1024 * 1024)
        except Exception:
            pass
    return values


def ollama_runtime_info(model_name: str) -> Dict[str, Any]:
    result = {
        "ollama_loaded_model": None,
        "ollama_model_size_bytes": None,
        "ollama_vram_size_bytes": None,
        "ollama_processor": None,
        "ollama_context_length": None,
    }
    try:
        import requests
        base = __import__("os").getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        response = requests.get(base + "/api/ps", timeout=2)
        if response.ok:
            for model in response.json().get("models", []):
                if model.get("name") == model_name or model.get("model") == model_name:
                    result["ollama_loaded_model"] = model.get("name") or model.get("model")
                    size = model.get("size")
                    size_vram = model.get("size_vram")
                    result["ollama_model_size_bytes"] = size if isinstance(size, int) else None
                    result["ollama_vram_size_bytes"] = size_vram if isinstance(size_vram, int) else None
                    result["ollama_processor"] = (
                        "GPU" if isinstance(size, (int, float)) and size_vram == size
                        else "CPU" if isinstance(size, (int, float)) and size_vram == 0
                        else "mixed" if isinstance(size, (int, float)) and isinstance(size_vram, (int, float))
                        else None
                    )
                    result["ollama_context_length"] = model.get("context_length")
                    break
    except Exception:
        pass
    return result


class ResourceSampler:
    """Sample Python-process RSS and system available RAM during one workflow."""

    def __init__(self, interval_seconds: float = 1.0):
        self.interval_seconds = max(0.1, float(interval_seconds))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples = []
        self._thread = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ResourceSampler has already been started")
        self._sample()
        self._thread = threading.Thread(target=self._run, name="benchmark-resource-sampler", daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        sample = local_resource_snapshot(include_gpu=False)
        sample["sampled_at_monotonic"] = time.monotonic()
        with self._lock:
            self._samples.append(sample)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 2))
        self._sample()
        with self._lock:
            samples = list(self._samples)
        rams = [s["system_available_ram_bytes"] for s in samples if isinstance(s.get("system_available_ram_bytes"), int)]
        rss = [s["process_rss_bytes"] for s in samples if isinstance(s.get("process_rss_bytes"), int)]
        return {
            "sample_count": len(samples),
            "min_system_available_ram_bytes": min(rams) if rams else None,
            "peak_benchmark_process_rss_bytes": max(rss) if rss else None,
            "sampling_interval_seconds": self.interval_seconds,
            "gpu_usage_percent": None,
            "cpu_usage_percent": None,
        }


def preflight_memory_safety(*, min_available_ram_gb: float,
                            available_bytes: int | None = None) -> Dict[str, Any]:
    """Fail before inference if available RAM cannot be measured or misses policy."""
    threshold = float(min_available_ram_gb)
    if threshold <= 0:
        raise ValueError("min_available_ram_gb must be greater than zero")
    if available_bytes is None:
        available_bytes = local_resource_snapshot(include_gpu=False).get("system_available_ram_bytes")
    if not isinstance(available_bytes, int) or available_bytes < 0:
        raise RuntimeError(
            "Memory safety preflight cannot read system available RAM; no benchmark cases were started."
        )
    available_gb = available_bytes / (1024 ** 3)
    result = {
        "status": "passed" if available_gb >= threshold else "failed",
        "min_available_ram_gb": threshold,
        "available_ram_bytes": available_bytes,
        "available_ram_gb": round(available_gb, 3),
        "model_memory_estimate_gb": None,
        "model_memory_estimate_note": "Model catalog estimate, not measured resident model memory.",
    }
    if available_gb < threshold:
        raise RuntimeError(
            f"Memory safety preflight failed: {available_gb:.2f} GiB available, "
            f"below configured minimum {threshold:.2f} GiB; no benchmark cases were started. "
            "Free memory or configure --min-available-ram-gb after reviewing the risk."
        )
    return result
