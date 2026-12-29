"""
Project TNN-XI (Part X: Experiments 47-49) Standalone Offline Autonomous Parent Runner
(Standard Library ONLY, Zero GPU Usage in Parent).

Guarantees:
  1. Parent imports ONLY Python stdlib (zero PyTorch/CUDA/VRAM usage).
  2. Double-launch guard via `results/v11_offline_workflow.pid` with live-PID verification.
  3. Launched with DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
     so mobile tethering disconnect or IDE exit NEVER interrupts the run.
  4. Runs Prod-Exp47 -> Prod-Exp48 -> Prod-Exp49 strictly offline (`--assert-offline`)
     and writes `V11_EXPERIMENTS_COMPLETE.flag` upon verified audit completion.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / "experiments").is_dir() and (p / "src").is_dir():
            return p
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _resolve_repo_root()
RESULTS_DIR = REPO_ROOT / "results"
PID_FILE = RESULTS_DIR / "v11_offline_workflow.pid"
LOG_FILE = RESULTS_DIR / "v11_offline_workflow.log"
CRASH_LOG = RESULTS_DIR / "v11_offline_crash.log"
COMPLETE_FLAG = RESULTS_DIR / "V11_EXPERIMENTS_COMPLETE.flag"
FAILED_FLAG = RESULTS_DIR / "V11_EXPERIMENTS_FAILED.flag"


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(msg: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as fp:
        fp.write(f"[{_now_str()}] {msg}\n")
        fp.flush()


def _win_no_window() -> Dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, timeout=10,
                encoding="utf-8", errors="replace", **_win_no_window(),
            )
            out = (res.stdout or "").strip()
            return bool(out) and (f'"{pid}"' in out) and ("INFO:" not in out)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def check_existing_runner() -> Optional[int]:
    if not PID_FILE.exists():
        return None
    try:
        old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    if old_pid == os.getpid():
        return None
    return old_pid if is_pid_alive(old_pid) else None


def build_offline_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["TNN_V5_ASSERT_OFFLINE"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    return env


def run_step(label: str, script_rel: str, args: List[str]) -> Tuple[bool, float]:
    script = REPO_ROOT / script_rel
    cmd = [sys.executable, str(script)] + list(args)
    env = build_offline_env()
    log_line(f"[STEP-START] {label} | cmd={script.name} {' '.join(args)}")
    t0 = time.time()
    tail_lines: List[str] = []

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_win_no_window(),
        )
        assert proc.stdout is not None
        for raw in proc.stdout:
            s = raw.rstrip("\r\n")
            if s:
                tail_lines.append(s)
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
                if any(
                    tok in s
                    for tok in (
                        "[vram-probe", "[pool-start]", "[pool-done]", "[worker-exit]",
                        "[worker-spawn]", "[Exp47", "[Exp48", "[Exp49",
                        "AUDIT COMPLETE", "ERROR", "Traceback", "RuntimeError",
                    )
                ):
                    log_line(f"  [{label}] {s}")
        rc = proc.wait()
        dur = time.time() - t0
        if rc != 0:
            joined = "\n    ".join(tail_lines[-20:])
            log_line(f"[STEP-FAIL] {label} rc={rc} dur={dur:.1f}s\n    {joined}")
            return False, dur
        log_line(f"[STEP-DONE] {label} rc=0 dur={dur:.1f}s ({dur / 60.0:.2f} min)")
        return True, dur
    except Exception as exc:
        dur = time.time() - t0
        log_line(f"[STEP-EXC] {label} dur={dur:.1f}s exc={exc}\n{traceback.format_exc()}")
        return False, dur


def run_offline_workflow() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = check_existing_runner()
    if existing is not None:
        log_line(f"[GUARD-ABORT] Existing workflow_tnn_v11_offline.py still alive (pid={existing}); exiting.")
        return

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    t_all = time.time()
    stage_results: Dict[str, Any] = {}
    all_ok = False

    log_line("=" * 76)
    log_line(f"[V11-WORKFLOW-START] pid={os.getpid()} repo={REPO_ROOT} offline=STRICT (Part X: Exp 47-49)")
    log_line("=" * 76)

    try:
        steps = [
            ("Prod-Exp47", "experiments/exp47_universal_neuos_guard.py", ["--run", "--plot", "--assert-offline"]),
            ("Prod-Exp48", "experiments/exp48_t1000_bullethole_fission.py", ["--run", "--plot", "--assert-offline"]),
            ("Prod-Exp49", "experiments/exp49_v11_part10_audit.py", ["--assert-offline"]),
        ]

        all_steps_rc0 = True
        for lbl, rel, args in steps:
            ok, dur = run_step(lbl, rel, args)
            stage_results[lbl] = {"ok": ok, "dur_sec": round(dur, 2)}
            if not ok:
                all_steps_rc0 = False
                if lbl in ("Prod-Exp47", "Prod-Exp48"):
                    # Keep going on Exp 48 if Exp 47 fails so partial work isn't wasted, but skip Exp 49 if JSON missing
                    continue
            time.sleep(3)

        # Verify Exp 49 overall integrity pass before permitting S0 sleep!
        audit_p = RESULTS_DIR / "exp49_v11_part10_audit.json"
        audit_pass = False
        if all_steps_rc0 and audit_p.exists():
            try:
                ad = json.loads(audit_p.read_text(encoding="utf-8"))
                audit_pass = bool(ad.get("integrity", {}).get("overall_pass", False))
            except Exception:
                audit_pass = False

        all_ok = bool(all_steps_rc0 and audit_pass)
        total_sec = time.time() - t_all
        payload = {
            "status": "COMPLETE" if all_ok else "FAILED",
            "completed_at": _now_str(),
            "total_wall_sec": round(total_sec, 2),
            "total_wall_hr": round(total_sec / 3600.0, 3),
            "audit_overall_pass": audit_pass,
            "stages": stage_results,
        }
        flag_p = COMPLETE_FLAG if all_ok else FAILED_FLAG
        flag_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log_line(f"[V11-WORKFLOW-END] status={payload['status']} audit_pass={audit_pass} total={total_sec/3600.0:.2f}h")
    except Exception as exc:
        log_line(f"[V11-WORKFLOW-FATAL] {exc}\n{traceback.format_exc()}")
        all_ok = False
    finally:
        try:
            if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID_FILE.unlink()
        except Exception:
            pass


def launch_detached() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = check_existing_runner()
    if existing is not None:
        print(f"ALREADY_RUNNING_PID={existing}")
        return existing

    env = build_offline_env()
    env["TNN_V11_DETACHED"] = "1"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker"]

    cflags_base = 0
    if os.name == "nt":
        cflags_base = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP

    crash_fp = open(CRASH_LOG, "a", encoding="utf-8")
    crash_fp.write(f"\n=== DETACHED LAUNCH {_now_str()} ===\n")
    crash_fp.flush()

    proc = None
    if os.name == "nt":
        CREATE_BREAKAWAY_FROM_JOB = 0x01000000
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT), env=env,
                stdin=subprocess.DEVNULL, stdout=crash_fp, stderr=crash_fp,
                creationflags=cflags_base | CREATE_BREAKAWAY_FROM_JOB, close_fds=True,
            )
            print("BREAKAWAY_FROM_JOB=True")
        except OSError:
            proc = None

    if proc is None:
        proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=env,
            stdin=subprocess.DEVNULL, stdout=crash_fp, stderr=crash_fp,
            creationflags=cflags_base, close_fds=True,
        )
        print("BREAKAWAY_FROM_JOB=False")
    crash_fp.close()

    print(f"DETACHED_PID={proc.pid}")
    print(f"PID_FILE={PID_FILE}")
    print(f"LOG_FILE={LOG_FILE}")
    print(f"CRASH_LOG={CRASH_LOG}")
    return int(proc.pid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()
    if args.detach:
        launch_detached()
        return
    run_offline_workflow()


if __name__ == "__main__":
    main()
