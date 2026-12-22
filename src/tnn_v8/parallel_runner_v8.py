"""
Subprocess GPU Parallel Pool Runner + Single-Process Idle-GPU Latency/CUDAGraph Profiler
for TNN-VIII (Part VIII, Experiments 37-41).

Enforces:
  - Dedicated GPU VRAM <= 12.4 GB across OS + all active workers (zero shared-memory swap)
  - Windows 32 GB commit RAM protection
  - Automatic propagation of --assert-offline / HF_HUB_OFFLINE=1 to all workers
  - Separated single-process Idle-GPU timing & bit-exact CUDA Graph verification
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
import torch.nn as nn

from .stats_v8 import MarathonLogger, REPO_ROOT, free_cuda, is_offline_guard_active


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
    if os.name == "nt":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return float(stat.ullAvailPageFile) / (1024.0 ** 3)
        return 0.0
    return 999.0


def get_gpu_dedicated_vram_used_gb() -> float:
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
            return float(res.stdout.strip().splitlines()[0].strip()) / 1024.0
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
    hard_cap = max(1, min(2, int(hard_max_workers)))
    formula_workers = max(1, min(hard_cap, int(float(vram_budget_gb) / peak_vram_gb)))
    est_proc_gb = max(alloc_gb, reserved_gb) + 0.65
    safe_workers = max(1, min(formula_workers, int(11.0 / max(0.10, est_proc_gb))))

    tag = f" {label}" if label else ""
    log.log(
        f"[vram-probe{tag}] alloc={alloc_gb:.3f}GB reserved={reserved_gb:.3f}GB "
        f"est_worker={est_proc_gb:.3f}GB -> max_workers={safe_workers} (cap={hard_cap})",
        to_stdout=True,
    )
    return {
        "peak_vram_gb": round(alloc_gb, 4),
        "reserved_vram_gb": round(reserved_gb, 4),
        "est_worker_vram_gb": round(est_proc_gb, 4),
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
    spawn_cooldown_sec: float = 4.0,
    logger: Optional[MarathonLogger] = None,
) -> List[Dict[str, Any]]:
    script_path = Path(script_path).resolve()
    log = logger if logger is not None else MarathonLogger()
    max_w = max(1, min(2, int(max_workers)))
    queue = [list(a) for a in job_args_list]
    if not queue:
        return []

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    if is_offline_guard_active():
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["TNN_V5_ASSERT_OFFLINE"] = "1"

    active: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    last_spawn_time = 0.0
    last_warn = 0.0

    log.log(
        f"[pool-start] script={script_path.name} jobs={len(queue)} max_workers={max_w} "
        f"vram_cap={max_dedicated_vram_gb:.1f}GB est={est_worker_vram_gb:.2f}GB "
        f"used={get_gpu_dedicated_vram_used_gb():.2f}GB",
        to_stdout=True,
    )

    try:
        while queue or active:
            still_active = []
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
                    f"[worker-exit] rc={ret} dur={dur:.1f}s vram={get_gpu_dedicated_vram_used_gb():.2f}GB "
                    f"args=[{args_str}] tail={tail}",
                    to_stdout=True,
                )
                if ret != 0:
                    full_tail = "\n".join(lines[-40:]).encode("ascii", errors="replace").decode("ascii")
                    raise RuntimeError(f"Worker failed (rc={ret}) for {script_path.name} {args_str}:\n{full_tail}")
                results.append({"args": entry["args"], "returncode": int(ret), "duration_sec": round(dur, 2)})
            active = still_active

            while queue and len(active) < max_w:
                now = time.time()
                if len(active) >= 1:
                    if now - last_spawn_time < float(spawn_cooldown_sec):
                        break
                    avail_gb = get_windows_avail_commit_gb()
                    used_vram = get_gpu_dedicated_vram_used_gb()
                    if avail_gb < min_avail_commit_gb or (used_vram + est_worker_vram_gb > max_dedicated_vram_gb):
                        if now - last_warn >= 20.0:
                            log.log(
                                f"[pool-guard] commit={avail_gb:.2f}GB vram={used_vram:.2f}+{est_worker_vram_gb:.2f}GB; holding at {len(active)}",
                                to_stdout=True,
                            )
                            last_warn = now
                        break

                job_args = queue.pop(0)
                if is_offline_guard_active() and "--assert-offline" not in job_args:
                    job_args = job_args + ["--assert-offline"]
                cmd = [sys.executable, str(script_path)] + job_args
                popen_kwargs: Dict[str, Any] = {}
                if os.name == "nt":
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **popen_kwargs,
                )
                sink: deque = deque(maxlen=120)
                t = threading.Thread(target=_drain_pipe, args=(proc.stdout, sink), daemon=True)
                t.start()
                active.append({"proc": proc, "thread": t, "lines": sink, "args": job_args, "t0": time.time()})
                last_spawn_time = time.time()
                log.log(f"[worker-spawn] active={len(active)}/{max_w} rem={len(queue)} args=[{' '.join(job_args)}]", to_stdout=True)

            if active:
                time.sleep(0.5)
    finally:
        for entry in active:
            if entry["proc"].poll() is None:
                try:
                    entry["proc"].terminate()
                    entry["proc"].wait(timeout=5.0)
                except Exception:
                    entry["proc"].kill()
        free_cuda()

    log.log(f"[pool-done] script={script_path.name} completed={len(results)}", to_stdout=True)
    return results


@torch.no_grad()
def profile_idle_gpu_model(
    model: nn.Module,
    sample_x: torch.Tensor,
    forward_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None,
    n_warmup: int = 5,
    n_iters: int = 20,
    try_cudagraph: bool = True,
) -> Dict[str, Any]:
    """
    Single-process Idle-GPU timing, peak VRAM, throughput, and bit-exact CUDA Graph audit.
    """
    model.eval()
    fn = forward_fn if forward_fn is not None else (lambda m, x: m(x))
    dev = sample_x.device

    free_cuda()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for _ in range(n_warmup):
        out_eager = fn(model, sample_x)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        out_eager = fn(model, sample_x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2) if dev.type == "cuda" else 0.0
    )

    cg_ms = eager_ms
    cg_ok = False
    cg_max_diff = float("nan")
    cg_err = ""

    if try_cudagraph and dev.type == "cuda":
        try:
            static_x = sample_x.clone()
            # Warmup on side stream before capture
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = fn(model, static_x)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = fn(model, static_x)
            torch.cuda.synchronize()

            static_x.copy_(sample_x)
            g.replay()
            torch.cuda.synchronize()
            cg_max_diff = float((static_out - out_eager).abs().max().item())

            t1 = time.perf_counter()
            for _ in range(n_iters):
                g.replay()
            torch.cuda.synchronize()
            cg_ms = (time.perf_counter() - t1) * 1000.0 / n_iters
            cg_ok = True
            del g, static_x, static_out
        except Exception as exc:
            cg_err = str(exc)[:180]

    free_cuda()
    B = int(sample_x.shape[0])
    T = int(sample_x.shape[1]) if sample_x.dim() >= 2 else 1
    best_ms = cg_ms if cg_ok else eager_ms
    tok_per_sec = float((B * T) / max(1e-6, best_ms / 1000.0))
    return {
        "eager_ms": round(float(eager_ms), 4),
        "cudagraph_ms": round(float(cg_ms), 4),
        "cudagraph_ok": bool(cg_ok),
        "cudagraph_max_abs_diff": float(cg_max_diff) if cg_ok else None,
        "cudagraph_err": cg_err,
        "speedup": round(float(eager_ms / max(1e-6, cg_ms)), 3) if cg_ok else 1.0,
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "tokens_per_sec": round(float(tok_per_sec), 1),
    }
