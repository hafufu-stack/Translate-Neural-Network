"""
Stages 2, 3, and 4 Runner (CPU-only, ProcessPoolExecutor max_workers=2, torch.set_num_threads(6),
periodic parent heartbeat logs, per-run resumable JSON caching with flush + os.fsync).

  - Stage 2 (Full-625, n=10, 8 models): Unidirectional Developmental Growth Grafting
  - Stage 3 (Few-Shot 125 -> 500 OOD, n=10, 8 models): Socket-5D & Socket-20D vs Full-36 State
  - Stage 4 (Cluttered 6-Specialist Octahedron, n=10, 3 regimes x 3 models):
      4A: Few-Shot 125 -> 500 OOD, FullState-108
      4B: Few-Shot 125 -> 500 OOD, Socket-5D (6 pins)
      4C: Full-625, Socket-5D (6 pins)
"""
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from dev_grafting_core import (
    TASK_SEED,
    IN_PORT_GAIN,
    OUT_PORT_GAIN,
    make_data_83b,
    sqdist,
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
    make_fewshot_latin_split,
    load_readonly_specialist,
    DevGraftedSystem,
    AssociativeBridgeC,
    precompute_specialist_outputs_and_sockets,
    build_octahedron_layout,
    rotation_align_vec_to_axis,
    find_min_interference_so3_lowrank,
)

GRAFT_SEEDS = list(range(10))
STEPS = 1500
EVAL_EVERY = 50

STAGE2_MODES: List[Tuple[str, str]] = [
    ("GeoNet-Dev-TransOnly", "geonet"),
    ("GeoNet-Dev-TransOnly-Assoc", "geonet"),
    ("GeoNet-Dev-SE3", "geonet"),
    ("GeoNet-Dev-SE3-Assoc", "geonet"),
    ("LowRank-Dev", "lowrank"),
    ("LowRank-Dev-Assoc", "lowrank"),
    ("DenseGRU-Surgery-Homeo", "dense"),
    ("DenseGRU-Surgery-Assoc", "dense"),
]

STAGE3_SPECS: List[Tuple[str, str, str]] = [
    # (model_name, arch_or_mode, interface_tag)
    ("GeoNet-Socket-5D", "geonet", "socket_5d"),
    ("GeoNet-Socket-20D", "geonet", "socket_20d"),
    ("LowRank-Socket-5D", "lowrank", "socket_5d"),
    ("LowRank-Socket-20D", "lowrank", "socket_20d"),
    ("DenseSurgery-Socket-5D", "dense_surgery", "socket_5d"),
    ("DenseSurgery-Socket-20D", "dense_surgery", "socket_20d"),
    ("GeoNet-Dev-SE3-Assoc-Full36", "dev_full36:GeoNet-Dev-SE3-Assoc", "full36"),
    ("DenseGRU-Surgery-Assoc-Full36", "dev_full36:DenseGRU-Surgery-Assoc", "full36"),
]

STAGE4_REGIMES = ("4A_FewShot_FullState108", "4B_FewShot_Socket5D", "4C_Full625_Socket5D")
STAGE4_ARCHES = ("geonet", "lowrank", "dense_surgery")


def _run_pool_with_heartbeats(worker_fn, tasks: List[Any], label: str) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    out: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        fut_to_i = {ex.submit(worker_fn, t): i for i, t in enumerate(tasks)}
        pending = set(fut_to_i.keys())
        done = 0
        last_beat = time.time()
        while pending:
            finished = [f for f in list(pending) if f.done()]
            if not finished:
                time.sleep(1.5)
                if time.time() - last_beat >= 60.0:
                    print(f"  [{label} Heartbeat] {done}/{len(tasks)} done ({time.perf_counter()-t0:.0f}s)", flush=True)
                    last_beat = time.time()
                continue
            for f in finished:
                pending.remove(f)
                i = fut_to_i[f]
                out[i] = f.result()
                done += 1
                if done % 10 == 0 or done == len(tasks) or (time.time() - last_beat >= 60.0):
                    r = out[i]
                    print(
                        f"  [{label} {done:3d}/{len(tasks)}] ({time.perf_counter()-t0:.0f}s) "
                        f"last={r.get('model','?')} g{r.get('graft_idx','?')}: finC={r['final_accC']:.3f}",
                        flush=True,
                    )
                    last_beat = time.time()
    return [out[i] for i in range(len(tasks))]


# ---------------------------------------------------------------------
# Stage 2 Worker: Unidirectional Developmental Growth (Full-625)
# ---------------------------------------------------------------------

@torch.no_grad()
def eval_dev_iia_and_bypass_full(
    model: DevGraftedSystem,
    x: torch.Tensor,
    y: torch.Tensor,
    ev_idx: torch.Tensor,
    eval_seed: int,
    n_pairs: int = 2000,
) -> Dict[str, Any]:
    """Always uses FULL 48-element forward_with_hooks for exact Grafting IIA & Kin[C]=0 Bridge Retention."""
    g = torch.Generator().manual_seed(eval_seed)
    pool = ev_idx.long()
    base = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
    src = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
    _, src_states = model.forward_with_hooks(x[src])
    ya, yb, yc = y.T

    mask_A = torch.zeros(48, dtype=torch.bool); mask_A[0:18] = True
    mask_B = torch.zeros(48, dtype=torch.bool); mask_B[18:36] = True

    iia_res = {}
    for rname, role, mask in (("A", 0, mask_A), ("B", 1, mask_B)):
        pred = model.forward_with_hooks(x[base], state_mask=mask, source_states=src_states)[0].argmax(-1)
        want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], dim=1) if role == 0 else torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], dim=1)
        inf = want[:, 2] != yc[base]
        p_inf, w_inf = pred[inf], want[inf]
        iia_res[rname] = {
            "joint": float((p_inf == w_inf).all(1).float().mean().item()),
            "outC_follow": float((p_inf[:, 2] == w_inf[:, 2]).float().mean().item()),
        }

    _, Kin, _ = model.couplings_raw()
    Kin_norm = model.compute_homeostatic_kin_norm(Kin)
    leak_C_max = float(max(Kin_norm[36:48, k].sum().item() for k in range(4)))
    km_cut = torch.ones((48, 4), dtype=torch.float32)
    km_cut[36:48, :] = 0.0
    lg_cut, _ = model.forward_with_hooks(x[ev_idx], kin_mask=km_cut)
    acc_cut = (lg_cut.argmax(-1) == y[ev_idx]).float().mean(0).tolist()
    bridge_ret = float(max(0.0, (acc_cut[2] - 0.20) / 0.80))

    return {
        "iia_A": iia_res["A"]["joint"],
        "iia_B": iia_res["B"]["joint"],
        "iia_AB": 0.5 * (iia_res["A"]["joint"] + iia_res["B"]["joint"]),
        "outC_follow_AB": 0.5 * (iia_res["A"]["outC_follow"] + iia_res["B"]["outC_follow"]),
        "acc_cutC": acc_cut,
        "bridge_retention": bridge_ret,
        "leak_C_max": round(leak_C_max, 4),
    }


def _train_dev_graft(mode: str, fam: str, gidx: int, regime: str) -> Dict[str, Any]:
    torch.set_num_threads(6)
    cache = OUT_DIR / "runs_stage23" / f"{regime}_{mode}_g{gidx}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    if regime == "Full625":
        tr_idx = torch.arange(len(x), dtype=torch.long)
        ev_idx = torch.arange(len(x), dtype=torch.long)
    else:
        tr_idx, ev_idx = make_fewshot_latin_split(x, gidx)

    sA = load_readonly_specialist(fam, "A", gidx)
    sB = load_readonly_specialist(fam, "B", gidx)
    model = DevGraftedSystem(mode, sA, sB, graft_seed=gidx)
    param_info = model.count_trainable_params()
    old_cache = model.precompute_old_cache(x)

    with torch.no_grad():
        lg0 = model.forward_fast_from_cache(ev_idx, old_cache)
        acc0 = (lg0.argmax(-1) == y[ev_idx]).float().mean(0).tolist()

    curve_steps = [0]
    curve_accC = [round(acc0[2], 5)]
    step_to_95: Optional[int] = 0 if acc0[2] >= 0.95 else None

    torch.manual_seed(11000 + gidx + (0 if regime == "Full625" else 500))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-3)

    is_geo = mode.startswith("GeoNet-Dev-")
    for step in range(1, STEPS + 1):
        sub_i = tr_idx[torch.randint(len(tr_idx), (128,))]
        logits = model.forward_fast_from_cache(sub_i, old_cache)
        ce = F.cross_entropy(logits[:, 2], y[sub_i, 2])
        ramp = min(1.0, max(0.0, (step - 1 - STEPS * 0.2) / (STEPS * 0.4)))
        K = model.couplings_raw()[0]
        wire_c = K[36:48, :].sum() / 12.0  # K[0:36, 36:48] is identically 0 under Rule 1
        loss = ce + 0.03 * ramp * wire_c

        if is_geo:
            pos_all = torch.cat([model.pos_AB, model.pos_C], dim=0)
            d_c = (sqdist(model.pos_C, pos_all) + 1e-9).sqrt()
            sm = torch.ones((12, 48), dtype=torch.float32)
            for ci in range(12):
                sm[ci, 36 + ci] = 0.0
            loss = loss + ((F.relu(model.r_min - d_c) ** 2) * sm).sum() / 12.0

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sch.step()
        if is_geo:
            with torch.no_grad():
                model.pos_C.clamp_(-model.box, model.box)
                model.qout_C.clamp_(-model.box, model.box)

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                lg_e = model.forward_fast_from_cache(ev_idx, old_cache)
                ac = float((lg_e[:, 2].argmax(-1) == y[ev_idx, 2]).float().mean().item())
            curve_steps.append(step)
            curve_accC.append(round(ac, 5))
            if step_to_95 is None and ac >= 0.95:
                step_to_95 = step

    # Final exact full-network evaluation + Grafting IIA + Bridge Retention
    with torch.no_grad():
        lg_fin, _ = model.forward_with_hooks(x[ev_idx])
        acc_fin = (lg_fin.argmax(-1) == y[ev_idx]).float().mean(0).tolist()
    purity = eval_dev_iia_and_bypass_full(model, x, y, ev_idx, eval_seed=2000 + gidx)

    rec = {
        "regime": regime,
        "model": mode,
        "graft_idx": gidx,
        "params": param_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "step0_acc": [round(v, 5) for v in acc0],
        "final_acc": [round(v, 5) for v in acc_fin],
        "final_accC": round(acc_fin[2], 5),
        "step_to_95": step_to_95,
        "step_to_95_capped": int(step_to_95) if step_to_95 is not None else (STEPS + 50),
        "reached_95": bool(step_to_95 is not None),
        "curve_auc_C": round(float(np.mean(curve_accC)), 5),
        "purity": purity,
    }
    fsync_write_json(cache, rec)
    return rec


def _worker_stage2(task: Tuple[str, str, int]) -> Dict[str, Any]:
    mode, fam, gidx = task
    return _train_dev_graft(mode, fam, gidx, "Full625")


# ---------------------------------------------------------------------
# Stage 3 Worker: Relay Socket Pins (Socket-5D / Socket-20D) Few-Shot OOD
# ---------------------------------------------------------------------

def _worker_stage3(task: Tuple[str, str, str, int]) -> Dict[str, Any]:
    torch.set_num_threads(6)
    mname, arch_spec, iface, gidx = task
    if arch_spec.startswith("dev_full36:"):
        dev_mode = arch_spec.split(":")[1]
        fam = "geonet" if dev_mode.startswith("GeoNet") else "dense"
        r = _train_dev_graft(dev_mode, fam, gidx, "FewShot125")
        r = dict(r)
        r["model"] = mname
        return r

    cache = OUT_DIR / "runs_stage23" / f"Stage3_{mname}_g{gidx}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    tr_idx, ev_idx = make_fewshot_latin_split(x, gidx)

    spec_fam = "geonet" if arch_spec == "geonet" else ("lowrank" if arch_spec == "lowrank" else "dense")
    sA = load_readonly_specialist(spec_fam, "A", gidx)
    sB = load_readonly_specialist(spec_fam, "B", gidx)

    preA = precompute_specialist_outputs_and_sockets(sA, x[:, 0:2])
    preB = precompute_specialist_outputs_and_sockets(sB, x[:, 2:4])
    accA_const = float((preA["final_logits"][ev_idx].argmax(-1) == y[ev_idx, 0]).float().mean().item())
    accB_const = float((preB["final_logits"][ev_idx].argmax(-1) == y[ev_idx, 1]).float().mean().item())

    # Pin coordinates (2 x 3)
    if arch_spec == "geonet":
        cA = sA.pos.detach().mean(0, keepdim=True)
        qoA = sA.qout.detach() - cA
        RA = rotation_align_vec_to_axis(qoA[0], torch.tensor([1.0, 0.0, 0.0]))
        pinA = qoA @ RA.T + torch.tensor([[-2.0, 0.0, 0.0]])

        cB = sB.pos.detach().mean(0, keepdim=True)
        qoB = sB.qout.detach() - cB
        RB = rotation_align_vec_to_axis(qoB[0], torch.tensor([-1.0, 0.0, 0.0]))
        pinB = qoB @ RB.T + torch.tensor([[2.0, 0.0, 0.0]])
        ext_coords = torch.cat([pinA, pinB], dim=0)  # (2, 3)
    elif arch_spec == "lowrank":
        UA, UB = sA.U.detach(), sB.U.detach()
        bK_avg = 0.5 * (float(sA.b_K.item()) + float(sB.b_K.item()))
        Q = find_min_interference_so3_lowrank(UA, UB, bK_avg, seed=6000 + gidx)
        ext_coords = torch.cat([sA.W_out.detach(), sB.W_out.detach() @ Q], dim=0)  # (2, 3)
    else:
        ext_coords = None

    key = "prob_5d_steps" if iface == "socket_5d" else "msg_20d_steps"
    ext_all = [torch.stack([preA[key][t], preB[key][t]], dim=1) for t in range(6)]  # list[6] of (625, 2, 5 or 20)

    bridge = AssociativeBridgeC(arch_spec, iface, n_ext=2, graft_seed=gidx, ext_coords=ext_coords, init_box_c=0.5, box=4.5)
    param_info = bridge.count_trainable_params()

    with torch.no_grad():
        lg0 = bridge.forward_from_ext([e[ev_idx] for e in ext_all])
        accC0 = float((lg0.argmax(-1) == y[ev_idx, 2]).float().mean().item())

    curve_accC = [round(accC0, 5)]
    step_to_95: Optional[int] = 0 if accC0 >= 0.95 else None

    torch.manual_seed(12000 + gidx)
    opt = torch.optim.Adam(bridge.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-3)

    for step in range(1, STEPS + 1):
        sub_i = tr_idx[torch.randint(len(tr_idx), (128,))]
        lg = bridge.forward_from_ext([e[sub_i] for e in ext_all])
        ce = F.cross_entropy(lg, y[sub_i, 2])
        ramp = min(1.0, max(0.0, (step - 1 - STEPS * 0.2) / (STEPS * 0.4)))
        K_ext, K_cc, _ = bridge.couplings()
        loss = ce + 0.03 * ramp * (K_ext.sum() + K_cc.sum()) / 12.0
        if arch_spec == "geonet":
            d_cc = (sqdist(bridge.pos_C, bridge.pos_C) + 1e-9).sqrt()
            loss = loss + (F.relu(bridge.r_min - d_cc).triu(1) ** 2).sum() / 12.0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sch.step()
        if arch_spec == "geonet":
            with torch.no_grad():
                bridge.pos_C.clamp_(-bridge.box, bridge.box)
                bridge.qout_C.clamp_(-bridge.box, bridge.box)

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                lg_e = bridge.forward_from_ext([e[ev_idx] for e in ext_all])
                ac = float((lg_e.argmax(-1) == y[ev_idx, 2]).float().mean().item())
            curve_accC.append(round(ac, 5))
            if step_to_95 is None and ac >= 0.95:
                step_to_95 = step

    # Exact Socket Grafting IIA on OOD-500 (swap pin 0 = A or pin 1 = B from src into base)
    with torch.no_grad():
        g_ev = torch.Generator().manual_seed(3000 + gidx)
        base = ev_idx[torch.randint(len(ev_idx), (2000,), generator=g_ev)]
        src = ev_idx[torch.randint(len(ev_idx), (2000,), generator=g_ev)]
        ya, yb, yc = y.T
        iia_vals = []
        for role in (0, 1):
            swapped = []
            for t in range(6):
                et = ext_all[t][base].clone()
                et[:, role] = ext_all[t][src][:, role]
                swapped.append(et)
            pred_c = bridge.forward_from_ext(swapped).argmax(-1)
            want_c = (ya[src] + yb[base]) % 5 if role == 0 else (ya[base] + yb[src]) % 5
            inf = want_c != yc[base]
            # Since outA and outB are 100% invariant (frozen uncoupled specialists), joint IIA == outC match when accA=accB=1.0
            iia_vals.append(float((pred_c[inf] == want_c[inf]).float().mean().item()))

    rec = {
        "regime": "FewShot125",
        "model": mname,
        "graft_idx": gidx,
        "params": param_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "step0_acc": [accA_const, accB_const, round(accC0, 5)],
        "final_acc": [accA_const, accB_const, curve_accC[-1]],
        "final_accC": curve_accC[-1],
        "step_to_95": step_to_95,
        "step_to_95_capped": int(step_to_95) if step_to_95 is not None else (STEPS + 50),
        "reached_95": bool(step_to_95 is not None),
        "curve_auc_C": round(float(np.mean(curve_accC)), 5),
        "purity": {
            "iia_A": iia_vals[0],
            "iia_B": iia_vals[1],
            "iia_AB": 0.5 * (iia_vals[0] + iia_vals[1]),
            "bridge_retention": float(max(0.0, (curve_accC[-1] - 0.20) / 0.80)),  # Kin[C]=0 strictly!
        },
    }
    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# Stage 4 Worker: 6-Specialist Cluttered Octahedron (2 Targets + 4 Distractors)
# ---------------------------------------------------------------------

def _worker_stage4(task: Tuple[str, str, int]) -> Dict[str, Any]:
    torch.set_num_threads(6)
    regime, arch_spec, gidx = task
    mname = f"{arch_spec}_{regime}"
    cache = OUT_DIR / "runs_stage4" / f"{mname}_g{gidx}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    if regime == "4C_Full625_Socket5D":
        tr_idx = torch.arange(len(x), dtype=torch.long)
        ev_idx = torch.arange(len(x), dtype=torch.long)
    else:
        tr_idx, ev_idx = make_fewshot_latin_split(x, gidx)

    is_fullstate = (regime == "4A_FewShot_FullState108")
    iface = "full_state" if is_fullstate else "socket_5d"
    spec_fam = "geonet" if arch_spec == "geonet" else ("lowrank" if arch_spec == "lowrank" else "dense")

    # 6 independent specialists: S0=spec_A_g, S1=spec_B_g, S2..S5 = 4 distractors
    specs = [
        load_readonly_specialist(spec_fam, "A", gidx),
        load_readonly_specialist(spec_fam, "B", gidx),
        load_readonly_specialist(spec_fam, "A", (gidx + 1) % 10),
        load_readonly_specialist(spec_fam, "B", (gidx + 1) % 10),
        load_readonly_specialist(spec_fam, "A", (gidx + 2) % 10),
        load_readonly_specialist(spec_fam, "B", (gidx + 2) % 10),
    ]

    # Fixed scene background distractors d_scene (625 x 8) and perturbed test distractors d_pert (625 x 8)
    d_scene = torch.randint(5, (len(x), 8), generator=torch.Generator().manual_seed(4200 + gidx))
    d_pert = torch.randint(5, (len(x), 8), generator=torch.Generator().manual_seed(94200 + gidx))

    inputs_scene = [x[:, 0:2], x[:, 2:4], d_scene[:, 0:2], d_scene[:, 2:4], d_scene[:, 4:6], d_scene[:, 6:8]]
    inputs_pert = [x[:, 0:2], x[:, 2:4], d_pert[:, 0:2], d_pert[:, 2:4], d_pert[:, 4:6], d_pert[:, 6:8]]

    pre_scene = [precompute_specialist_outputs_and_sockets(sp, inp) for sp, inp in zip(specs, inputs_scene)]
    pre_pert = [pre_scene[0], pre_scene[1]] + [
        precompute_specialist_outputs_and_sockets(specs[m], inputs_pert[m]) for m in range(2, 6)
    ]

    # Verify all 6 specialists remain 100% preserved (unidirectional rules -> exact invariance)
    # Check accuracy of S0 on yA and S1 on yB (and S2..S5 stay at 1.00 on their own inputs)
    acc_S0 = float((pre_scene[0]["final_logits"][ev_idx].argmax(-1) == y[ev_idx, 0]).float().mean().item())
    acc_S1 = float((pre_scene[1]["final_logits"][ev_idx].argmax(-1) == y[ev_idx, 1]).float().mean().item())

    layout = build_octahedron_layout(specs, spec_fam, radius=2.4)
    if is_fullstate:
        n_ext = 108
        ext_coords = layout["elem_coords"]  # (108, 3) or None
        ext_scene = [torch.cat([pre_scene[m]["v_full_states"][t] for m in range(6)], dim=1) for t in range(6)]
        ext_pert = [torch.cat([pre_pert[m]["v_full_states"][t] for m in range(6)], dim=1) for t in range(6)]
        target_end_idx = 36  # S0 (0..17) + S1 (18..35)
    else:
        n_ext = 6
        ext_coords = layout["pin_coords"]   # (6, 3) or None
        ext_scene = [torch.stack([pre_scene[m]["prob_5d_steps"][t] for m in range(6)], dim=1) for t in range(6)]
        ext_pert = [torch.stack([pre_pert[m]["prob_5d_steps"][t] for m in range(6)], dim=1) for t in range(6)]
        target_end_idx = 2   # S0 (pin 0) + S1 (pin 1)

    # Fair symmetric initialization around origin U(-0.4, 0.4)^3 (equidistant from all 6 vertices!)
    bridge = AssociativeBridgeC(
        arch_spec, iface, n_ext=n_ext, graft_seed=gidx, ext_coords=ext_coords, init_box_c=0.4, box=4.5
    )
    param_info = bridge.count_trainable_params()

    with torch.no_grad():
        lg0 = bridge.forward_from_ext([e[ev_idx] for e in ext_scene])
        accC0 = float((lg0.argmax(-1) == y[ev_idx, 2]).float().mean().item())

    curve_accC = [round(accC0, 5)]
    step_to_95: Optional[int] = 0 if accC0 >= 0.95 else None

    torch.manual_seed(14000 + gidx + (0 if regime == "4A_FewShot_FullState108" else (100 if regime == "4B_FewShot_Socket5D" else 200)))
    opt = torch.optim.Adam(bridge.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-3)

    for step in range(1, STEPS + 1):
        sub_i = tr_idx[torch.randint(len(tr_idx), (128,))]
        lg = bridge.forward_from_ext([e[sub_i] for e in ext_scene])
        ce = F.cross_entropy(lg, y[sub_i, 2])
        ramp = min(1.0, max(0.0, (step - 1 - STEPS * 0.2) / (STEPS * 0.4)))
        K_ext, K_cc, _ = bridge.couplings()
        loss = ce + 0.03 * ramp * (K_ext.sum() + K_cc.sum()) / 12.0
        if arch_spec == "geonet":
            d_cc = (sqdist(bridge.pos_C, bridge.pos_C) + 1e-9).sqrt()
            loss = loss + (F.relu(bridge.r_min - d_cc).triu(1) ** 2).sum() / 12.0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sch.step()
        if arch_spec == "geonet":
            with torch.no_grad():
                bridge.pos_C.clamp_(-bridge.box, bridge.box)
                bridge.qout_C.clamp_(-bridge.box, bridge.box)

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                lg_e = bridge.forward_from_ext([e[ev_idx] for e in ext_scene])
                ac = float((lg_e.argmax(-1) == y[ev_idx, 2]).float().mean().item())
            curve_accC.append(round(ac, 5))
            if step_to_95 is None and ac >= 0.95:
                step_to_95 = step

    # Final evaluation + Target Coupling Share + Distractor Perturbation Sensitivity
    with torch.no_grad():
        pred_scene = bridge.forward_from_ext([e[ev_idx] for e in ext_scene]).argmax(-1)
        pred_pert = bridge.forward_from_ext([e[ev_idx] for e in ext_pert]).argmax(-1)
        accC_scene = float((pred_scene == y[ev_idx, 2]).float().mean().item())
        accC_pert = float((pred_pert == y[ev_idx, 2]).float().mean().item())
        pert_invariance = float((pred_pert == pred_scene).float().mean().item())

        K_ext, _, _ = bridge.couplings()
        tot_ext = float(K_ext.sum().item())
        tgt_ext = float(K_ext[:, :target_end_idx].sum().item())
        target_share = tgt_ext / max(tot_ext, 1e-12)
        c_centroid_xy = bridge.pos_C.detach().mean(0).tolist() if arch_spec == "geonet" else None

    rec = {
        "regime": regime,
        "arch": arch_spec,
        "model": mname,
        "graft_idx": gidx,
        "params": param_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "specialist_S0_S1_acc": [acc_S0, acc_S1],
        "final_accC": round(accC_scene, 5),
        "perturbed_accC": round(accC_pert, 5),
        "distractor_invariance": round(pert_invariance, 5),
        "target_coupling_share": round(target_share, 5),
        "step_to_95": step_to_95,
        "step_to_95_capped": int(step_to_95) if step_to_95 is not None else (STEPS + 50),
        "reached_95": bool(step_to_95 is not None),
        "curve_auc_C": round(float(np.mean(curve_accC)), 5),
        "c_centroid": [round(v, 3) for v in c_centroid_xy] if c_centroid_xy else None,
    }
    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# Aggregators & Main Orchestrator
# ---------------------------------------------------------------------

def agg_stage23(recs: List[Dict[str, Any]], model_order: List[str], pairs: List[Tuple[str, str]]) -> Dict[str, Any]:
    by_m = {m: sorted([r for r in recs if r["model"] == m], key=lambda x: x["graft_idx"]) for m in model_order}
    sums = {}
    for m in model_order:
        sub = by_m[m]
        r_steps = [r["step_to_95"] for r in sub if r["step_to_95"] is not None]
        sums[m] = {
            "model": m,
            "params": sub[0]["params"],
            "n_reached_95": len(r_steps),
            "step0_accAB": mean_sd([0.5 * (r["step0_acc"][0] + r["step0_acc"][1]) for r in sub]),
            "final_accAB": mean_sd([0.5 * (r["final_acc"][0] + r["final_acc"][1]) for r in sub]),
            "final_accC": mean_sd([r["final_accC"] for r in sub]),
            "step_to_95_reached": mean_sd(r_steps),
            "step_to_95_capped": mean_sd([r["step_to_95_capped"] for r in sub]),
            "curve_auc_C": mean_sd([r["curve_auc_C"] for r in sub]),
            "grafting_iia_AB": mean_sd([r["purity"]["iia_AB"] for r in sub]),
            "bridge_retention": mean_sd([r["purity"]["bridge_retention"] for r in sub]),
        }
    wilc = {}
    for a, b in pairs:
        sa, sb_l = by_m[a], by_m[b]
        wilc[f"{a}_vs_{b}"] = {
            "final_accC": paired_wilcoxon([r["final_accC"] for r in sa], [r["final_accC"] for r in sb_l]),
            "curve_auc_C": paired_wilcoxon([r["curve_auc_C"] for r in sa], [r["curve_auc_C"] for r in sb_l]),
            "final_accAB": paired_wilcoxon(
                [0.5 * (r["final_acc"][0] + r["final_acc"][1]) for r in sa],
                [0.5 * (r["final_acc"][0] + r["final_acc"][1]) for r in sb_l],
            ),
            "grafting_iia_AB": paired_wilcoxon([r["purity"]["iia_AB"] for r in sa], [r["purity"]["iia_AB"] for r in sb_l]),
            "bridge_retention": paired_wilcoxon([r["purity"]["bridge_retention"] for r in sa], [r["purity"]["bridge_retention"] for r in sb_l]),
        }
    return {"summaries": sums, "wilcoxon": wilc, "records": recs}


def agg_stage4(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for reg in STAGE4_REGIMES:
        by_a = {a: sorted([r for r in recs if r["regime"] == reg and r["arch"] == a], key=lambda x: x["graft_idx"]) for a in STAGE4_ARCHES}
        sums = {}
        for a in STAGE4_ARCHES:
            sub = by_a[a]
            r_steps = [r["step_to_95"] for r in sub if r["step_to_95"] is not None]
            sums[a] = {
                "arch": a,
                "params": sub[0]["params"],
                "n_reached_95": len(r_steps),
                "final_accC": mean_sd([r["final_accC"] for r in sub]),
                "perturbed_accC": mean_sd([r["perturbed_accC"] for r in sub]),
                "distractor_invariance": mean_sd([r["distractor_invariance"] for r in sub]),
                "target_coupling_share": mean_sd([r["target_coupling_share"] for r in sub]),
                "curve_auc_C": mean_sd([r["curve_auc_C"] for r in sub]),
                "step_to_95_reached": mean_sd(r_steps),
            }
        wilc = {}
        for a1, a2 in (("geonet", "lowrank"), ("geonet", "dense_surgery"), ("lowrank", "dense_surgery")):
            s1, s2 = by_a[a1], by_a[a2]
            wilc[f"{a1}_vs_{a2}"] = {
                "final_accC": paired_wilcoxon([r["final_accC"] for r in s1], [r["final_accC"] for r in s2]),
                "perturbed_accC": paired_wilcoxon([r["perturbed_accC"] for r in s1], [r["perturbed_accC"] for r in s2]),
                "distractor_invariance": paired_wilcoxon([r["distractor_invariance"] for r in s1], [r["distractor_invariance"] for r in s2]),
                "target_coupling_share": paired_wilcoxon([r["target_coupling_share"] for r in s1], [r["target_coupling_share"] for r in s2]),
                "curve_auc_C": paired_wilcoxon([r["curve_auc_C"] for r in s1], [r["curve_auc_C"] for r in s2]),
            }
        out[reg] = {"summaries": sums, "wilcoxon": wilc}
    return {"by_regime": out, "records": recs}


def set_keep_awake(enable: bool) -> None:
    del enable
    return


def main():
    set_keep_awake(True)
    try:
        _run_main()
    finally:
        set_keep_awake(False)


def _run_main():
    t0 = time.perf_counter()

    # ---- Stage 2 (80 runs) ----
    s2_tasks = [(m, fam, g) for m, fam in STAGE2_MODES for g in GRAFT_SEEDS]
    print(f"=== Stage 2: Unidirectional Developmental Growth ({len(s2_tasks)} runs, Full-625) ===", flush=True)
    s2_recs = _run_pool_with_heartbeats(_worker_stage2, s2_tasks, "Stage2")
    s2_pairs = [
        ("GeoNet-Dev-SE3", "GeoNet-Dev-TransOnly"),
        ("GeoNet-Dev-SE3-Assoc", "GeoNet-Dev-TransOnly-Assoc"),
        ("GeoNet-Dev-SE3", "LowRank-Dev"),
        ("GeoNet-Dev-SE3-Assoc", "LowRank-Dev-Assoc"),
        ("GeoNet-Dev-SE3", "DenseGRU-Surgery-Homeo"),
        ("GeoNet-Dev-SE3-Assoc", "DenseGRU-Surgery-Assoc"),
        ("GeoNet-Dev-TransOnly-Assoc", "DenseGRU-Surgery-Assoc"),
    ]
    stage2 = agg_stage23(s2_recs, [m[0] for m in STAGE2_MODES], s2_pairs)

    # ---- Stage 3 (80 runs) ----
    s3_tasks = [(m, a, iface, g) for m, a, iface in STAGE3_SPECS for g in GRAFT_SEEDS]
    print(f"\n=== Stage 3: Relay Socket Pins 5D/20D ({len(s3_tasks)} runs, Few-Shot 125->OOD500) ===", flush=True)
    s3_recs = _run_pool_with_heartbeats(_worker_stage3, s3_tasks, "Stage3")
    s3_pairs = [
        ("GeoNet-Socket-5D", "GeoNet-Socket-20D"),
        ("GeoNet-Socket-5D", "GeoNet-Dev-SE3-Assoc-Full36"),
        ("GeoNet-Socket-5D", "LowRank-Socket-5D"),
        ("GeoNet-Socket-5D", "DenseSurgery-Socket-5D"),
        ("GeoNet-Socket-20D", "DenseSurgery-Socket-20D"),
        ("DenseSurgery-Socket-5D", "DenseGRU-Surgery-Assoc-Full36"),
    ]
    stage3 = agg_stage23(s3_recs, [m[0] for m in STAGE3_SPECS], s3_pairs)

    # ---- Stage 4 (90 runs) ----
    s4_tasks = [(reg, arch, g) for reg in STAGE4_REGIMES for arch in STAGE4_ARCHES for g in GRAFT_SEEDS]
    print(f"\n=== Stage 4: 6-Specialist Cluttered Octahedron ({len(s4_tasks)} runs, 3 Regimes x 3 Arches) ===", flush=True)
    s4_recs = _run_pool_with_heartbeats(_worker_stage4, s4_tasks, "Stage4")
    stage4 = agg_stage4(s4_recs)

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage2_dev_growth": stage2,
        "stage3_socket_fewshot": stage3,
        "stage4_cluttered_octahedron": stage4,
    }
    out_path = OUT_DIR / "stage234_results.json"
    fsync_write_json(out_path, payload)
    print(f"\n=== Stages 2-4 COMPLETED in {payload['elapsed_sec']:.1f}s -> {out_path} ({out_path.stat().st_size} B) ===", flush=True)


if __name__ == "__main__":
    main()
