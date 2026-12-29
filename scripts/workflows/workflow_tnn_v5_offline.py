"""
TNN V5 (Part VIII: Experiments 37-41) Completely Offline Autonomous Batch Orchestrator.

Key Guarantees:
  1. Strictly Offline Execution (--assert-offline): sets HF_HUB_OFFLINE=1 and monkey-patches
     socket.socket.connect / socket.create_connection to forbid all outbound network traffic.
  2. Tether-Disconnect Resilient Detached Execution (--detach): launches an independent Windows
     process group (DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP) flushing progress to
     results/v5_offline_workflow.log so disconnecting mobile tethering does not interrupt GPU runs.
  3. Checkpoint Resumability: skips already-finished (task, model, seed) checkpoints automatically.
  4. Completion Flag: writes results/V5_EXPERIMENTS_COMPLETE.flag upon batch completion.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / "experiments").is_dir() and (p / "src").is_dir():
            return p
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _resolve_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.stats_v8 import (
    DEFAULT_V5_LOG,
    RESULTS_DIR,
    MarathonLogger,
    atomic_write_json,
    enable_offline_guard,
    free_cuda,
)

PID_FILE = RESULTS_DIR / "v5_offline_workflow.pid"
CRASH_LOG = RESULTS_DIR / "v5_offline_crash.log"
COMPLETE_FLAG = RESULTS_DIR / "V5_EXPERIMENTS_COMPLETE.flag"


def _win_no_window_kwargs() -> Dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _run_step(script_rel: str, extra_args: List[str], logger: MarathonLogger, assert_offline: bool) -> float:
    script = REPO_ROOT / script_rel
    cmd = [sys.executable, str(script)] + list(extra_args)
    if assert_offline and "--assert-offline" not in cmd:
        cmd.append("--assert-offline")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    if assert_offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["TNN_V5_ASSERT_OFFLINE"] = "1"

    logger.log(f"[STEP-START] {script.name} {' '.join(extra_args)}", to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")))
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_win_no_window_kwargs(),
    )
    dur = time.time() - t0
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-1800:]
        err_tail_ascii = err_tail.encode("ascii", errors="replace").decode("ascii")
        logger.log(f"[STEP-FAIL] {script.name} rc={proc.returncode} dur={dur:.1f}s tail={err_tail_ascii}", to_stdout=True)
        raise RuntimeError(f"Step {script.name} failed with rc={proc.returncode}:\n{err_tail_ascii}")
    logger.log(f"[STEP-DONE] {script.name} dur={dur:.1f}s ({dur/60.0:.2f} min)", to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")))
    free_cuda()
    return dur


def run_calibration(logger: MarathonLogger) -> Dict[str, Any]:
    """
    Accurately separates per-epoch training time (`eval_test=False`) from one-time
    end-of-seed test/fault evaluation time across representative models of Exp 37-40,
    confirming the complete autonomous batch fits inside the 6-9 hour budget.
    """
    import torch
    from experiments import (
        exp37_waveformer_interference as e37,
        exp38_tnn_guard_sensor_faults as e38,
        exp39_spatial_moe_self_healing as e39,
        exp40_morphowave_former as e40,
    )

    logger.log("[CALIBRATE] Measuring separated train/epoch vs test-eval timings...", to_stdout=True)
    if torch.cuda.is_available():
        _ = torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")
        torch.cuda.synchronize()

    def _time_train_ep(fn_ep1, fn_ep2) -> float:
        fn_ep1()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        free_cuda()
        t0 = time.time()
        fn_ep1()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time() - t0
        free_cuda()
        t0 = time.time()
        fn_ep2()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.time() - t0
        free_cuda()
        return max(0.05, t2 - t1)

    # Measure key models (light + heavy) per experiment
    wf1 = _time_train_ep(
        lambda: e37.train_and_eval_one_seed("WFC", "WF1_Standard_RoPE_Transformer", 42, 3e-3, 1, False, False),
        lambda: e37.train_and_eval_one_seed("WFC", "WF1_Standard_RoPE_Transformer", 42, 3e-3, 2, False, False),
    )
    wf3 = _time_train_ep(
        lambda: e37.train_and_eval_one_seed("WFC", "WF3_WaveFormer_Full", 42, 3e-3, 1, False, False),
        lambda: e37.train_and_eval_one_seed("WFC", "WF3_WaveFormer_Full", 42, 3e-3, 2, False, False),
    )
    wf4 = _time_train_ep(
        lambda: e37.train_and_eval_one_seed("WFC", "WF4_WaveFormer_O1_PhasorState", 42, 3e-3, 1, False, False),
        lambda: e37.train_and_eval_one_seed("WFC", "WF4_WaveFormer_O1_PhasorState", 42, 3e-3, 2, False, False),
    )
    # Exp37: 8 seeds, WFA(35ep+45val)+WFB(30ep+45val,0.55x)+WFC(30ep+45val) = 763 T256-equiv ep per variant
    e37_ser = ((wf1 + wf1 * 1.4 + wf3 + wf4) * 763.0 + 12 * 8 * 2.0) / 3600.0
    e37_par = e37_ser / 1.65

    tg3 = _time_train_ep(
        lambda: e38.train_and_eval_one_seed("TGA_UCIHAR", "TG3_FaultTrained_UnitDropout_GRU", 42, 3e-3, 1, False, False),
        lambda: e38.train_and_eval_one_seed("TGA_UCIHAR", "TG3_FaultTrained_UnitDropout_GRU", 42, 3e-3, 2, False, False),
    )
    tg4 = _time_train_ep(
        lambda: e38.train_and_eval_one_seed("TGA_UCIHAR", "TG4_TNN_Guard_FP32", 42, 3e-3, 1, False, False),
        lambda: e38.train_and_eval_one_seed("TGA_UCIHAR", "TG4_TNN_Guard_FP32", 42, 3e-3, 2, False, False),
    )
    # Exp38: 10 seeds, 35ep+48val=398ep, HAR + ECG (~0.75x HAR) -> 1.75x HAR per variant
    e38_ser = (((0.8 + 0.35 + tg3 + tg4 + tg4 * 1.25) * 1.75 * 398.0) + 10 * 10 * 18.0) / 3600.0
    e38_par = e38_ser / 1.70

    sm5 = _time_train_ep(
        lambda: e39.train_and_eval_one_seed("SMA_WikiText2", "SM5_Spatial_MoE_T1000", 42, 3e-3, 1, False, False),
        lambda: e39.train_and_eval_one_seed("SMA_WikiText2", "SM5_Spatial_MoE_T1000", 42, 3e-3, 2, False, False),
    )
    # Exp39: 8 seeds, 40ep+54val=374ep, 10 jobs
    e39_ser = (sm5 * 0.92 * 374.0 * 10.0 + 10 * 8 * 3.0) / 3600.0
    e39_par = e39_ser / 1.65

    mw1 = _time_train_ep(
        lambda: e40.train_and_eval_one_seed("MWA_WikiText2", "MW1_Standard_RoPE_Transformer", 42, 3e-3, 1, False, False),
        lambda: e40.train_and_eval_one_seed("MWA_WikiText2", "MW1_Standard_RoPE_Transformer", 42, 3e-3, 2, False, False),
    )
    mw4 = _time_train_ep(
        lambda: e40.train_and_eval_one_seed("MWA_WikiText2", "MW4_MorphoWave_Former", 42, 3e-3, 1, False, False),
        lambda: e40.train_and_eval_one_seed("MWA_WikiText2", "MW4_MorphoWave_Former", 42, 3e-3, 2, False, False),
    )
    # Exp40: 5 seeds, MWA(35+45=220) + MWB(40+54=254) = 474ep per variant
    e40_ser = ((mw1 + mw1 * 1.4 + mw1 * 1.2 + mw4) * 474.0 + 8 * 5 * 5.0) / 3600.0
    e40_par = e40_ser / 1.60

    report = {
        "Exp37": {"wf1_ep_s": round(wf1, 2), "wf3_ep_s": round(wf3, 2), "wf4_ep_s": round(wf4, 2), "est_serial_hr": round(e37_ser, 2), "est_parallel2_hr": round(e37_par, 2)},
        "Exp38": {"tg3_ep_s": round(tg3, 2), "tg4_ep_s": round(tg4, 2), "est_serial_hr": round(e38_ser, 2), "est_parallel2_hr": round(e38_par, 2)},
        "Exp39": {"sm5_ep_s": round(sm5, 2), "est_serial_hr": round(e39_ser, 2), "est_parallel2_hr": round(e39_par, 2)},
        "Exp40": {"mw1_ep_s": round(mw1, 2), "mw4_ep_s": round(mw4, 2), "est_serial_hr": round(e40_ser, 2), "est_parallel2_hr": round(e40_par, 2)},
        "TOTAL": {
            "est_serial_hr": round(e37_ser + e38_ser + e39_ser + e40_ser + 0.15, 2),
            "est_parallel2_hr": round(e37_par + e38_par + e39_par + e40_par + 0.15, 2),
        },
    }
    for k, v in report.items():
        logger.log(f"  [CAL] {k}: {v}", to_stdout=True)
    atomic_write_json(RESULTS_DIR / "v5_calibration_report.json", report)
    return report


def launch_detached(assert_offline: bool) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["TNN_V5_DETACHED"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    if assert_offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["TNN_V5_ASSERT_OFFLINE"] = "1"

    cmd = [sys.executable, str(Path(__file__).resolve()), "--assert-offline"] if assert_offline else [sys.executable, str(Path(__file__).resolve())]
    cflags = 0
    if os.name == "nt":
        cflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP

    crash_fp = open(CRASH_LOG, "a", encoding="utf-8")
    crash_fp.write(f"\n=== DETACHED LAUNCH {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    crash_fp.flush()

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=crash_fp,
        stderr=crash_fp,
        creationflags=cflags,
        close_fds=True,
    )
    crash_fp.close()

    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    print(f"DETACHED_PID={proc.pid}")
    print(f"WORKFLOW_LOG={DEFAULT_V5_LOG}")
    print(f"CRASH_LOG={CRASH_LOG}")
    return int(proc.pid)


def run_workflow(smoke: bool, assert_offline: bool) -> None:
    if assert_offline:
        enable_offline_guard()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not smoke:
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    logger = MarathonLogger(DEFAULT_V5_LOG)
    t_all = time.time()
    mode_tag = "SMOKE" if smoke else "FULL_PRODUCTION"
    logger.log("=" * 72, to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")))
    logger.log(
        f"[WORKFLOW-START] Project TNN V5 (Part VIII, Exp 37-41) mode={mode_tag} "
        f"assert_offline={assert_offline} pid={os.getpid()}",
        to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")),
    )
    logger.log("=" * 72, to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")))

    try:
        # Step 0: Verify offline cache integrity with zero network access
        _run_step("experiments/prepare_v5_datasets.py", ["--verify-only"], logger, assert_offline=assert_offline)

        # Steps 1-5: Exp 37 -> Exp 38 -> Exp 39 -> Exp 40 -> Exp 41
        step_args = ["--run", "--plot"] + (["--smoke"] if smoke else [])
        steps = [
            ("experiments/exp37_waveformer_interference.py", step_args),
            ("experiments/exp38_tnn_guard_sensor_faults.py", step_args),
            ("experiments/exp39_spatial_moe_self_healing.py", step_args),
            ("experiments/exp40_morphowave_former.py", step_args),
            ("experiments/exp41_v8_statistical_audit.py", (["--smoke"] if smoke else [])),
        ]
        timings: Dict[str, float] = {}
        for rel, args in steps:
            timings[Path(rel).name] = round(_run_step(rel, args, logger, assert_offline=assert_offline), 2)

        total_sec = time.time() - t_all
        logger.log(
            f"[WORKFLOW-COMPLETE] mode={mode_tag} total_time={total_sec:.1f}s ({total_sec/3600.0:.2f}h)",
            to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")),
        )

        if not smoke:
            audit_path = RESULTS_DIR / "exp41_v8_statistical_audit.json"
            audit_summary = {}
            if audit_path.exists():
                a = json.loads(audit_path.read_text(encoding="utf-8"))
                audit_summary = {
                    "integrity_pass": a.get("integrity", {}).get("overall_integrity_pass"),
                    "scorecard_tally": a.get("scorecard_tally"),
                }
            flag_payload = {
                "status": "COMPLETE",
                "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_wall_sec": round(total_sec, 2),
                "total_wall_hr": round(total_sec / 3600.0, 3),
                "step_timings_sec": timings,
                "audit_summary": audit_summary,
            }
            atomic_write_json(COMPLETE_FLAG, flag_payload)
            logger.log(f"[FLAG-WRITTEN] {COMPLETE_FLAG}", to_stdout=not bool(os.environ.get("TNN_V5_DETACHED")))
    finally:
        free_cuda()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--detach", action="store_true")
    args = ap.parse_args()

    if args.detach:
        launch_detached(assert_offline=args.assert_offline or True)
        return

    if args.calibrate:
        if args.assert_offline:
            enable_offline_guard()
        run_calibration(MarathonLogger(DEFAULT_V5_LOG))
        return

    run_workflow(smoke=args.smoke, assert_offline=args.assert_offline)


if __name__ == "__main__":
    main()
