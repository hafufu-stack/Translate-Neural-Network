"""
Subprocess GPU Parallel Pool Runner with Windows 32GB Commit RAM Guard
and <= 12.5 GB Dedicated VRAM Spillover Guard.

Each child Python process executes 1 independent (scale, task, condition) job and exits,
allowing Windows and CUDA to reclaim 100% of virtual commit RAM and VRAM after every job.
"""
import ctypes
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from .stats_v7 import MarathonLogger, REPO_ROOT, free_cuda


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_windows_avail_commit_gb() -> float:
    """Returns available Windows commit pagefile memory in GiB via GlobalMemoryStatusEx."""
    if os.name == "nt":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return float(stat.ullAvailPageFile) / (1024.0 ** 3)
        return 0.0
    try:
        info: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    val = parts[1].strip().split()[0]
                    info[parts[0].strip()] = int(val)
        if "CommitLimit" in info and "Committed_AS" in info:
            avail_kb = max(0, info["CommitLimit"] - info["Committed_AS"])
            return float(avail_kb) / (1024.0 ** 2)
        if "MemAvailable" in info:
            return float(info["MemAvailable"]) / (1024.0 ** 2)
    except OSError:
        pass
    return 999.0


def get_gpu_dedicated_vram_used_gb() -> float:
    """Queries live total dedicated GPU VRAM usage in GiB via nvidia-smi."""
    if not torch.cuda.is_available():
        return 0.0
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3.0,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0].strip()
            return float(first_line) / 1024.0
    except Exception:
        pass
    return 0.0


def probe_single_batch_vram(
    probe_fn: Callable[[], None],
    vram_budget_gb: float = 12.0,
    hard_max_workers: int = 2,
    logger: Optional[MarathonLogger] = None,
    label: str = "",
) -> Dict[str, Any]:
    """
    Runs a single-process 1-batch forward+backward probe, measures
    torch.cuda.max_memory_allocated() and max_memory_reserved(), frees CUDA memory,
    and computes max_workers = max(1, min(hard_max_workers, int(vram_budget_gb / peak_vram_gb)))
    with an explicit dedicated-VRAM ceiling guard (<= 12.5 GB total across OS + workers).
    """
    log = logger if logger is not None else MarathonLogger()
    if not torch.cuda.is_available():
        return {
            "peak_vram_gb": 0.0,
            "reserved_vram_gb": 0.0,
            "est_worker_vram_gb": 0.5,
            "max_workers": max(1, int(hard_max_workers)),
        }

    free_cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    probe_fn()
    torch.cuda.synchronize()

    alloc_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    reserved_gb = float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3)
    free_cuda()

    peak_vram_gb = max(0.05, alloc_gb)
    hard_cap = max(1, int(hard_max_workers))
    formula_workers = max(1, min(hard_cap, int(float(vram_budget_gb) / peak_vram_gb)))

    # Account for ~0.55 GB CUDA context/driver overhead per subprocess so OS (~1.0 GB) + workers <= 12.5 GB
    est_proc_gb = max(alloc_gb, reserved_gb) + 0.55
    safe_workers = max(1, min(formula_workers, int(11.5 / max(0.10, est_proc_gb))))

    tag = f" {label}" if label else ""
    log.log(
        f"[vram-probe{tag}] max_allocated={alloc_gb:.3f} GB max_reserved={reserved_gb:.3f} GB "
        f"est_worker={est_proc_gb:.3f} GB -> max_workers={safe_workers} "
        f"(formula={formula_workers}, hard_max={hard_cap}, budget={vram_budget_gb:.1f} GB)",
        to_stdout=True,
    )
    return {
        "peak_vram_gb": round(alloc_gb, 4),
        "reserved_vram_gb": round(reserved_gb, 4),
        "est_worker_vram_gb": round(est_proc_gb, 4),
        "formula_workers": int(formula_workers),
        "max_workers": int(safe_workers),
    }


def _drain_pipe(pipe: Any, sink: deque) -> None:
    try:
        for line in pipe:
            sink.append(line.rstrip("\r\n"))
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _ascii_tail(lines: Sequence[str], max_lines: int = 3) -> str:
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    joined = " | ".join(non_empty[-max_lines:]) if non_empty else "(no output)"
    return joined.encode("ascii", errors="replace").decode("ascii")


def run_job_queue_parallel(
    script_path: Path,
    job_args_list: List[List[str]],
    max_workers: int,
    min_avail_commit_gb: float = 2.8,
    max_dedicated_vram_gb: float = 12.4,
    est_worker_vram_gb: float = 1.8,
    spawn_cooldown_sec: float = 4.5,
    logger: Optional[MarathonLogger] = None,
) -> List[Dict[str, Any]]:
    """
    Runs a queue of independent worker subprocesses up to `max_workers` concurrently,
    guarding BOTH:
      1. Windows 32GB commit RAM (`get_windows_avail_commit_gb() >= min_avail_commit_gb`)
      2. Dedicated GPU VRAM (`used_vram_gb + est_worker_vram_gb <= max_dedicated_vram_gb`, <= 12.5 GB)
    before spawning any additional worker beyond 1 active worker.
    """
    script_path = Path(script_path).resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Worker script not found: {script_path}")

    log = logger if logger is not None else MarathonLogger()
    max_w = max(1, int(max_workers))
    queue = [list(a) for a in job_args_list]
    if not queue:
        return []

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

    active: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    last_mem_warn = 0.0
    last_vram_warn = 0.0
    last_spawn_time = 0.0

    log.log(
        f"[pool start] script={script_path.name} jobs={len(queue)} max_workers={max_w} "
        f"vram_cap={max_dedicated_vram_gb:.2f}GB est_worker={est_worker_vram_gb:.2f}GB "
        f"used_vram={get_gpu_dedicated_vram_used_gb():.2f}GB avail_commit={get_windows_avail_commit_gb():.2f}GB",
        to_stdout=True,
    )

    try:
        while queue or active:
            # 1. Reap finished workers
            still_active: List[Dict[str, Any]] = []
            for entry in active:
                ret = entry["proc"].poll()
                if ret is None:
                    still_active.append(entry)
                    continue
                entry["thread"].join(timeout=5.0)
                dur = time.time() - entry["t0"]
                lines = list(entry["lines"])
                tail = _ascii_tail(lines, max_lines=3)
                args_str = " ".join(entry["args"])
                log.log(
                    f"[worker exit] rc={ret} dur={dur:.1f}s vram={get_gpu_dedicated_vram_used_gb():.2f}GB "
                    f"args=[{args_str}] tail={tail}",
                    to_stdout=True,
                )
                if ret != 0:
                    full_tail = "\n".join(lines[-40:]).encode("ascii", errors="replace").decode("ascii")
                    raise RuntimeError(
                        f"Worker failed (rc={ret}) for {script_path.name} {args_str}:\n{full_tail}"
                    )
                results.append(
                    {
                        "args": entry["args"],
                        "returncode": int(ret),
                        "duration_sec": round(dur, 2),
                        "tail": tail,
                    }
                )
            active = still_active

            # 2. Spawn new workers while capacity, Windows commit RAM, and dedicated VRAM (<= 12.5 GB) permit
            while queue and len(active) < max_w:
                now = time.time()
                if len(active) >= 1:
                    # Wait briefly after spawning previous worker so its first batch VRAM is visible in nvidia-smi
                    if now - last_spawn_time < float(spawn_cooldown_sec):
                        break

                    avail_gb = get_windows_avail_commit_gb()
                    if avail_gb < float(min_avail_commit_gb):
                        if now - last_mem_warn >= 20.0:
                            log.log(
                                f"[pool ram-guard] commit_gb={avail_gb:.2f} < {min_avail_commit_gb:.2f}; "
                                f"waiting with active={len(active)} pending={len(queue)}",
                                to_stdout=True,
                            )
                            last_mem_warn = now
                        break

                    used_vram = get_gpu_dedicated_vram_used_gb()
                    projected_vram = used_vram + max(0.80, float(est_worker_vram_gb))
                    if used_vram > 0.0 and (projected_vram > float(max_dedicated_vram_gb) or used_vram >= 11.6):
                        if now - last_vram_warn >= 30.0:
                            log.log(
                                f"[pool vram-guard] used_vram={used_vram:.2f}GB + est={est_worker_vram_gb:.2f}GB "
                                f"> cap={max_dedicated_vram_gb:.2f}GB; keeping active={len(active)} pending={len(queue)}",
                                to_stdout=True,
                            )
                            last_vram_warn = now
                        break

                job_args = queue.pop(0)
                cmd = [sys.executable, "-u", str(script_path)] + job_args
                lines_buf: deque = deque(maxlen=400)
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                t_reader = threading.Thread(target=_drain_pipe, args=(proc.stdout, lines_buf), daemon=True)
                t_reader.start()
                last_spawn_time = time.time()
                active.append(
                    {
                        "proc": proc,
                        "thread": t_reader,
                        "lines": lines_buf,
                        "args": job_args,
                        "t0": last_spawn_time,
                    }
                )
                log.log(
                    f"[worker spawn] pid={proc.pid} active={len(active)}/{max_w} "
                    f"vram_before={get_gpu_dedicated_vram_used_gb():.2f}GB args=[{' '.join(job_args)}]",
                    to_stdout=True,
                )

            if active:
                time.sleep(0.30)
    except Exception:
        for entry in active:
            try:
                if entry["proc"].poll() is None:
                    entry["proc"].terminate()
            except Exception:
                pass
        for entry in active:
            try:
                entry["proc"].wait(timeout=3.0)
            except Exception:
                pass
        raise

    log.log(f"[pool done] script={script_path.name} completed_jobs={len(results)}", to_stdout=True)
    return results
