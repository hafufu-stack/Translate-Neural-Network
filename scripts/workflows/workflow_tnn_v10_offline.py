"""
Project TNN-X / NeuOS-Morpho Suite (Part IX, Experiments 43-46)
Standalone Offline Autonomous Parent Runner (Standard Library ONLY, Zero GPU Usage in Parent).

Guarantees:
  1. Parent process imports ONLY Python stdlib (zero PyTorch/CUDA/VRAM overhead).
  2. Double-launch guard via `results/v10_offline_workflow.pid` with live-PID verification.
  3. Timestamped, immediately flushed logging to `results/v10_offline_workflow.log`.
  4. CPU-only 60s polling until active `exp42_waveformer_bimodality_cure.py` exits AND
     `results/exp42_waveformer_bimodality_cure.json` is written, followed by a 15s cooldown.
  5. Sequential strictly-offline local subprocess execution:
       (a) --smoke --run --plot --assert-offline for Exp 43, 44, 45 + Exp 46 --smoke audit
       (b) Exp 43 (--run --plot --assert-offline)
       (c) Exp 44 (--run --plot --assert-offline)
       (d) Exp 45 (--run --plot --assert-offline)
       (e) Exp 46 (--assert-offline): full audit JSON, synthesis PNG/PDF, papers/REPORT_v10_part9.md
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
FIGURES_DIR = REPO_ROOT / "figures"
PAPERS_DIR = REPO_ROOT / "papers"

PID_FILE = RESULTS_DIR / "v10_offline_workflow.pid"
LOG_FILE = RESULTS_DIR / "v10_offline_workflow.log"
CRASH_LOG = RESULTS_DIR / "v10_offline_crash.log"
EXP42_JSON = RESULTS_DIR / "exp42_waveformer_bimodality_cure.json"
COMPLETE_FLAG = RESULTS_DIR / "V10_EXPERIMENTS_COMPLETE.flag"
PARTIAL_FLAG = RESULTS_DIR / "V10_EXPERIMENTS_PARTIAL.flag"
SMOKE_FAIL_FLAG = RESULTS_DIR / "V10_SMOKE_FAILED.flag"

POLL_INTERVAL_SEC = 60
COOLDOWN_AFTER_EXP42_SEC = 15


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(msg: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{_now_str()}] {msg}\n"
    with open(LOG_FILE, "a", encoding="utf-8") as fp:
        fp.write(line)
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
                capture_output=True,
                text=True,
                timeout=10,
                encoding="utf-8",
                errors="replace",
                **_win_no_window(),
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
        raw = PID_FILE.read_text(encoding="utf-8").strip()
        old_pid = int(raw)
    except Exception:
        return None
    if old_pid == os.getpid():
        return None
    if is_pid_alive(old_pid):
        return old_pid
    return None


def count_exp42_processes() -> Tuple[int, str]:
    """CPU-only process query for active exp42_waveformer_bimodality_cure.py Python workers."""
    ps_cmd = (
        "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
        "| Where-Object { $_.CommandLine -like '*exp42_waveformer_bimodality_cure.py*' }; "
        "$c = ($p | Measure-Object).Count; "
        "$pids = ($p | ForEach-Object { $_.ProcessId }) -join ','; "
        "Write-Output \"$c|$pids\""
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
            **_win_no_window(),
        )
        out = (res.stdout or "").strip().splitlines()
        if out:
            parts = out[-1].strip().split("|", 1)
            cnt = int(parts[0].strip())
            pids = parts[1].strip() if len(parts) > 1 else ""
            return cnt, pids
    except Exception as exc:
        log_line(f"[WAIT-WARN] Process poll failed ({exc}); assuming still active this tick.")
        return -1, "poll_error"
    return -1, "empty_output"


def is_valid_json_file(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def wait_for_exp42_completion() -> None:
    log_line(
        "Exp 42 完了待機開始: monitoring exp42_waveformer_bimodality_cure.py exit "
        f"and {EXP42_JSON.name} (poll={POLL_INTERVAL_SEC}s, cooldown={COOLDOWN_AFTER_EXP42_SEC}s)."
    )
    zero_proc_streak = 0
    tick = 0
    while True:
        tick += 1
        cnt, pids = count_exp42_processes()
        json_ok = is_valid_json_file(EXP42_JSON)

        if cnt == 0 and json_ok:
            log_line(
                f"[WAIT-DONE] Exp 42 exited cleanly (procs=0) and {EXP42_JSON.name} is valid. "
                f"Cooling down {COOLDOWN_AFTER_EXP42_SEC}s..."
            )
            time.sleep(COOLDOWN_AFTER_EXP42_SEC)
            return

        if cnt == 0 and not json_ok:
            zero_proc_streak += 1
            log_line(
                f"[WAIT-TICK {tick}] exp42_procs=0, json_ready=False "
                f"(zero_streak={zero_proc_streak}/3)."
            )
            if zero_proc_streak >= 3:
                log_line(
                    "[WAIT-WARN] Exp 42 has 0 active processes for 3 consecutive polls without "
                    f"{EXP42_JSON.name}; proceeding after {COOLDOWN_AFTER_EXP42_SEC}s cooldown."
                )
                time.sleep(COOLDOWN_AFTER_EXP42_SEC)
                return
        else:
            zero_proc_streak = 0
            if tick == 1 or tick % 5 == 0:
                log_line(
                    f"[WAIT-TICK {tick}] exp42_procs={cnt} (pids={pids}), "
                    f"json_ready={json_ok}; sleeping {POLL_INTERVAL_SEC}s."
                )
        time.sleep(POLL_INTERVAL_SEC)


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
                # Forward key milestone lines into parent workflow log for easy monitoring
                if any(
                    tok in s
                    for tok in (
                        "[vram-probe",
                        "[pool-start]",
                        "[pool-done]",
                        "[worker-exit]",
                        "[worker-spawn]",
                        "[Exp43",
                        "[Exp44",
                        "[Exp45",
                        "[Exp46",
                        "AUDIT COMPLETE",
                        "ERROR",
                        "Traceback",
                        "RuntimeError",
                    )
                ):
                    log_line(f"  [{label}] {s}")
        rc = proc.wait()
        dur = time.time() - t0
        if rc != 0:
            joined_tail = "\n    ".join(tail_lines[-20:])
            log_line(f"[STEP-FAIL] {label} rc={rc} dur={dur:.1f}s\n    {joined_tail}")
            return False, dur
        log_line(f"[STEP-DONE] {label} rc=0 dur={dur:.1f}s ({dur / 60.0:.2f} min)")
        return True, dur
    except Exception as exc:
        dur = time.time() - t0
        log_line(f"[STEP-EXC] {label} dur={dur:.1f}s exc={exc}\n{traceback.format_exc()}")
        return False, dur


def cleanup_smoke_artifacts() -> None:
    removed = 0
    for folder in (RESULTS_DIR, FIGURES_DIR):
        if not folder.exists():
            continue
        for pat in ("smoke_exp43*", "smoke_exp44*", "smoke_exp45*", "smoke_exp46*"):
            for p in folder.glob(pat):
                try:
                    p.unlink()
                    removed += 1
                except Exception:
                    pass
    log_line(f"[CLEANUP] Removed {removed} temporary smoke_exp43..46 artifact files.")


def run_offline_workflow() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = check_existing_runner()
    if existing is not None:
        log_line(f"[GUARD-ABORT] Existing workflow_tnn_v10_offline.py still alive (pid={existing}); exiting.")
        return

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    t_all = time.time()
    stage_results: Dict[str, Any] = {}
    all_prod_ok = False

    log_line("=" * 76)
    log_line(f"[V10-WORKFLOW-START] pid={os.getpid()} repo={REPO_ROOT} offline=STRICT")
    log_line("=" * 76)

    try:
        # 1. Wait for active Exp 42 completion (CPU-only polling, zero GPU interference)
        wait_for_exp42_completion()

        # 2. (a) Full offline smoke test suite across Exp 43, 44, 45, and Exp 46 audit
        smoke_steps = [
            ("Smoke-Exp43", "experiments/exp43_verification_controls.py", ["--smoke", "--run", "--plot", "--assert-offline"]),
            ("Smoke-Exp44", "experiments/exp44_tile_fission_fusion_neuos.py", ["--smoke", "--run", "--plot", "--assert-offline"]),
            ("Smoke-Exp45", "experiments/exp45_slow_coordinate_adaptation.py", ["--smoke", "--run", "--plot", "--assert-offline"]),
            ("Smoke-Exp46", "experiments/exp46_v10_synthesis_audit.py", ["--smoke", "--assert-offline"]),
        ]
        smoke_ok = True
        for lbl, rel, args in smoke_steps:
            ok, dur = run_step(lbl, rel, args)
            stage_results[lbl] = {"ok": ok, "dur_sec": round(dur, 2)}
            if not ok:
                smoke_ok = False
                break

        if smoke_ok:
            smoke_audit_p = RESULTS_DIR / "smoke_exp46_v10_synthesis_audit.json"
            if smoke_audit_p.exists():
                sa = json.loads(smoke_audit_p.read_text(encoding="utf-8"))
                ig = sa.get("integrity", {})
                log_line(f"[SMOKE-AUDIT] integrity={ig}")
                if not ig.get("overall_pass", False):
                    smoke_ok = False
                    log_line("[SMOKE-FAIL] smoke_exp46 integrity.overall_pass is False; aborting production.")
            else:
                smoke_ok = False
                log_line("[SMOKE-FAIL] smoke_exp46_v10_synthesis_audit.json not found.")

        if not smoke_ok:
            SMOKE_FAIL_FLAG.write_text(
                json.dumps({"status": "SMOKE_FAILED", "time": _now_str(), "stages": stage_results}, indent=2),
                encoding="utf-8",
            )
            log_line(f"[ABORT] Written {SMOKE_FAIL_FLAG.name}; aborting production workflow.")
            return

        cleanup_smoke_artifacts()
        log_line("[SMOKE-PASS] All Exp 43-46 offline smoke & bit-exact CUDA Graph checks PASSED.")

        # 3. (b)-(d) Production GPU experiments (independent try/continue so partial progress is preserved)
        prod_steps = [
            ("Prod-Exp43", "experiments/exp43_verification_controls.py", ["--run", "--plot", "--assert-offline"]),
            ("Prod-Exp44", "experiments/exp44_tile_fission_fusion_neuos.py", ["--run", "--plot", "--assert-offline"]),
            ("Prod-Exp45", "experiments/exp45_slow_coordinate_adaptation.py", ["--run", "--plot", "--assert-offline"]),
        ]
        prod_ok = True
        for lbl, rel, args in prod_steps:
            ok, dur = run_step(lbl, rel, args)
            stage_results[lbl] = {"ok": ok, "dur_sec": round(dur, 2)}
            if not ok:
                prod_ok = False
            time.sleep(5)

        # 4. (e) Exp 46 synthesis audit & REPORT_v10_part9.md
        req_jsons = [
            RESULTS_DIR / "exp43_verification_controls.json",
            RESULTS_DIR / "exp44_tile_fission_fusion_neuos.json",
            RESULTS_DIR / "exp45_slow_coordinate_adaptation.json",
        ]
        if all(is_valid_json_file(p) for p in req_jsons):
            ok46, dur46 = run_step("Prod-Exp46", "experiments/exp46_v10_synthesis_audit.py", ["--assert-offline"])
            stage_results["Prod-Exp46"] = {"ok": ok46, "dur_sec": round(dur46, 2)}
            all_prod_ok = prod_ok and ok46
        else:
            missing = [p.name for p in req_jsons if not is_valid_json_file(p)]
            log_line(f"[STEP-SKIP] Prod-Exp46 skipped due to missing JSONs: {missing}")
            stage_results["Prod-Exp46"] = {"ok": False, "missing": missing}
            all_prod_ok = False

        total_sec = time.time() - t_all
        payload = {
            "status": "COMPLETE" if all_prod_ok else "PARTIAL",
            "completed_at": _now_str(),
            "total_wall_sec": round(total_sec, 2),
            "total_wall_hr": round(total_sec / 3600.0, 3),
            "stages": stage_results,
        }
        flag_path = COMPLETE_FLAG if all_prod_ok else PARTIAL_FLAG
        flag_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log_line(
            f"[V10-WORKFLOW-END] status={payload['status']} "
            f"total={total_sec / 3600.0:.2f}h flag={flag_path.name}"
        )
    except Exception as exc:
        log_line(f"[V10-WORKFLOW-FATAL] {exc}\n{traceback.format_exc()}")
    finally:
        # Clean up PID file if still owned by this process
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
    env["TNN_V10_DETACHED"] = "1"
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
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=crash_fp,
                stderr=crash_fp,
                creationflags=cflags_base | CREATE_BREAKAWAY_FROM_JOB,
                close_fds=True,
            )
            print("BREAKAWAY_FROM_JOB=True")
        except OSError:
            proc = None

    if proc is None:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=crash_fp,
            stderr=crash_fp,
            creationflags=cflags_base,
            close_fds=True,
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
    ap.add_argument("--detach", action="store_true", help="Spawn independent Windows detached parent process")
    ap.add_argument("--worker", action="store_true", help="Internal flag when running as detached parent")
    args = ap.parse_args()

    if args.detach:
        launch_detached()
        return
    run_offline_workflow()


if __name__ == "__main__":
    main()
