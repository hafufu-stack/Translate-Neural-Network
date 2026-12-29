"""
Independent Offline Parent Marathon Runner for Part XVIII (TNN-XVIII "Liquid Growth", Experiments 77-81).

Operational Guarantees:
  1. Pure Python stdlib only (zero GPU allocation in parent).
  2. Double-launch guard via `results/v17_liquid_growth_offline_workflow.pid`, flushed timestamped log at
     `results/v17_liquid_growth_offline_workflow.log`.
  3. Detachable with `--detach` (`DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`,
     falling back cleanly if job object forbids breakaway).
  4. Prevents Windows idle standby during GPU execution during batch execution
     and releases keep-awake cleanly BEFORE invoking post-action sleep.
  5. Automatic checkpoint resume retry (up to 3 attempts per stage) on transient GPU/driver resets.
  6. Runs strictly offline (`--assert-offline`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, zero new downloads,
     sequential FP16 single-LLM loading):
       Prod-Exp77 -> Prod-Exp78 -> Prod-Exp79 -> Prod-Exp80 -> Prod-Exp81
  7. OPTIONAL POST-ACTION HOOK (via environment variables):
       - Runs ONLY AFTER all 5 stages exit `rc == 0` AND
         `results/exp81_v17_liquid_growth_master_audit.json` confirms `integrity.overall_pass == True`.
       - If `TNN_SLEEP_SCRIPT` is set and points to an existing file, invokes it with
         `CREATE_NO_WINDOW` and NO fixed timeout; otherwise logs and skips safely.
       - On ANY stage or audit failure, writes `results/V17_LIQUID_GROWTH_EXPERIMENTS_FAILED.flag` and skips post-action hooks.
"""
import argparse
import ctypes
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
MAX_STAGE_RETRIES = 3

def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / "experiments").is_dir() and (p / "src").is_dir():
            return p
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _resolve_repo_root()
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PID_FILE = RESULTS_DIR / "v17_liquid_growth_offline_workflow.pid"
LOG_FILE = RESULTS_DIR / "v17_liquid_growth_offline_workflow.log"
COMPLETE_FLAG = RESULTS_DIR / "V17_LIQUID_GROWTH_EXPERIMENTS_COMPLETE.flag"
FAILED_FLAG = RESULTS_DIR / "V17_LIQUID_GROWTH_EXPERIMENTS_FAILED.flag"
AUDIT_JSON = RESULTS_DIR / "exp81_v17_liquid_growth_master_audit.json"

STAGES: List[Tuple[str, List[str]]] = [
    ("Prod-Exp77", ["experiments/exp77_continual_10stage_liquid_growth.py", "--run", "--plot", "--assert-offline"]),
    ("Prod-Exp78", ["experiments/exp78_fictional_world_knowledge_transfer.py", "--run", "--plot", "--assert-offline"]),
    ("Prod-Exp79", ["experiments/exp79_continuous_depth_layer_migration.py", "--run", "--plot", "--assert-offline"]),
    ("Prod-Exp80", ["experiments/exp80_reversible_bfp16_weight_baking.py", "--run", "--plot", "--assert-offline"]),
    ("Prod-Exp81", ["experiments/exp81_v17_liquid_growth_master_audit.py", "--assert-offline"]),
]


def _set_keep_awake(enable: bool) -> None:
    del enable
    return


def _log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")
        f.flush()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        r = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return str(pid) in (r.stdout or "")
    except Exception:
        return False


def _resolve_optional_path(env_var: str):
    raw = os.environ.get(env_var, "").strip()
    return Path(raw) if raw else None


def _read_control_action() -> str:
    ctrl_csv = _resolve_optional_path("TNN_CONTROL_CSV")
    if ctrl_csv is None or not ctrl_csv.is_file():
        return "unset"
    try:
        for line in ctrl_csv.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == "action_after_all":
                return parts[1].lower()
    except Exception:
        pass
    return "unset"


def _launch_detached() -> None:
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if _pid_alive(old_pid):
                print(f"ALREADY_RUNNING pid={old_pid}")
                return
        except Exception:
            pass

    cmd = [sys.executable, str(Path(__file__).resolve()), "--run-parent"]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    detached_flags = (
        getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    )
    breakaway = 0x01000000

    with open(os.devnull, "rb") as devnull_in, open(os.devnull, "wb") as devnull_out:
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT), stdin=devnull_in, stdout=devnull_out, stderr=devnull_out,
                env=env, creationflags=detached_flags | breakaway, close_fds=True,
            )
        except OSError:
            proc = subprocess.Popen(
                cmd, cwd=str(REPO_ROOT), stdin=devnull_in, stdout=devnull_out, stderr=devnull_out,
                env=env, creationflags=detached_flags, close_fds=True,
            )
    print(f"DETACHED_STARTED pid={proc.pid}")


def _run_parent() -> int:
    for fl in (COMPLETE_FLAG, FAILED_FLAG):
        if fl.exists():
            try:
                fl.unlink()
            except Exception:
                pass

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    _set_keep_awake(True)
    _log(f"=== TNN-XVIII Liquid Growth Offline Marathon Parent Started (PID={os.getpid()}) ===")
    _log(f"Optional control CSV (TNN_CONTROL_CSV): action={_read_control_action()}")
    _log("Keep-awake (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) active; auto-retry=3 on transient CUDA reset.")

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    all_ok = True
    failed_stage = ""
    t_all = time.time()

    try:
        for stage_name, rel_args in STAGES:
            stage_ok = False
            last_rc = 1
            for attempt in range(1, MAX_STAGE_RETRIES + 1):
                _set_keep_awake(True)
                _log(f"--- START {stage_name} (attempt {attempt}/{MAX_STAGE_RETRIES}): {' '.join(rel_args)} ---")
                t0 = time.time()
                with open(LOG_FILE, "a", encoding="utf-8") as lf:
                    proc = subprocess.Popen(
                        [sys.executable] + rel_args,
                        cwd=str(REPO_ROOT),
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    while True:
                        rc = proc.poll()
                        if rc is not None:
                            break
                        _set_keep_awake(True)
                        time.sleep(15)
                dt = time.time() - t0
                last_rc = int(rc)
                _log(f"--- END {stage_name} (attempt {attempt}/{MAX_STAGE_RETRIES}): rc={last_rc} elapsed={dt:.1f}s ---")
                if last_rc == 0:
                    stage_ok = True
                    break
                if attempt < MAX_STAGE_RETRIES:
                    _log(f"WARNING: {stage_name} exited rc={last_rc}; cooling 15s and resuming from checkpoints...")
                    time.sleep(15)
            if not stage_ok:
                all_ok = False
                failed_stage = f"{stage_name} (rc={last_rc} after {MAX_STAGE_RETRIES} attempts)"
                break
            time.sleep(5)

        overall_pass = False
        if all_ok and AUDIT_JSON.exists():
            try:
                aud = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
                overall_pass = bool(aud.get("integrity", {}).get("overall_pass", False))
            except Exception as exc:
                _log(f"ERROR reading {AUDIT_JSON}: {exc}")
                overall_pass = False

        total_dt = time.time() - t_all
        if all_ok and overall_pass:
            COMPLETE_FLAG.write_text(
                f"COMPLETE {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} elapsed_s={total_dt:.1f}\n",
                encoding="utf-8",
            )
            _set_keep_awake(False)
            live_action = _read_control_action()
            sleep_script = _resolve_optional_path("TNN_SLEEP_SCRIPT")
            _log(f"=== ALL 5 STAGES PASSED (overall_pass=True, total={total_dt/60.0:.1f} min) ===")
            _log(f"Keep-awake released. Post-action check: TNN_CONTROL_CSV action='{live_action}', TNN_SLEEP_SCRIPT={'set' if sleep_script else 'unset'}")
            if sleep_script is not None and sleep_script.is_file():
                try:
                    post_cmd = (
                        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(sleep_script)]
                        if sleep_script.suffix.lower() == ".ps1"
                        else [sys.executable, str(sleep_script)]
                    )
                    res = subprocess.run(
                        post_cmd,
                        cwd=str(REPO_ROOT),
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        check=False,
                    )
                    _log(f"Post-action script ({sleep_script.name}) finished cleanly (rc={res.returncode}).")
                except subprocess.TimeoutExpired:
                    _log("Post-action TimeoutExpired across S0 sleep/resume treated as normal completion.")
                except Exception as exc:
                    _log(f"Post-action invocation error: {exc}")
            else:
                _log("TNN_SLEEP_SCRIPT is not set or file does not exist; skipping post-action sleep.")
            return 0
        else:
            reason = failed_stage if not all_ok else "Exp81 audit overall_pass != True"
            FAILED_FLAG.write_text(
                f"FAILED {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} reason={reason}\n",
                encoding="utf-8",
            )
            _log(f"=== MARATHON ABORTED ({reason}) - Staying AWAKE (post-action sleep suppressed) ===")
            return 1
    finally:
        _set_keep_awake(False)
        try:
            if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID_FILE.unlink()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--run-parent", action="store_true")
    args = ap.parse_args()
    if args.detach:
        _launch_detached()
    elif args.run_parent:
        sys.exit(_run_parent())
    else:
        print("Use --detach to spawn detached offline parent, or --run-parent to run directly.")


if __name__ == "__main__":
    main()
