"""
Shared utilities for TNN-XIX (Part XIX: GeoNet Morphological White-Box Suite):
  - Sonnet 3 Sanity Gates helpers (Gate 1 trivial baselines & unsolved separation,
    Gate 2 zero-intervention identity check, Gate 3 fairness & zero-NaN sanitizers)
  - Paired stats over jointly-solved seeds (Holm-Bonferroni, Wilcoxon, Cohen's dz, TOST)
  - 100% offline zero-CDN interactive HTML5 Canvas 3D rotatable / animated viewer
  - GPU peak VRAM safety probe (always <= 4.0 GB)
"""
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_series,
    enable_offline_guard,
    free_cuda,
    holm_bonferroni,
    paired_test_v8,
)
from src.tnn_v18_whitebox import MAX_PEAK_VRAM_GB, SOLVED_ACC_THRESH

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PAPERS_DIR: Path = REPO_ROOT / "papers"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def configure_single_thread_cpu() -> None:
    """Prevent OpenMP/MKL thread contention on tiny N=32..48 GeoNet tensors."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None so JSON stays strictly RFC-8259 valid."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def compute_trivial_baselines(y: torch.Tensor, num_classes: int = 5) -> Dict[str, Any]:
    """
    Gate 1 helper: compute input-blind trivial predictors on ground-truth labels y.
      - y shape: (M,) or (M, T) integer class indices in [0, num_classes-1]
    Returns uniform chance (1/P), majority-class accuracy per task, and marginal-distribution CE.
    """
    y_cpu = y.detach().cpu()
    if y_cpu.dim() == 1:
        y_cpu = y_cpu.unsqueeze(1)
    n_samples, n_tasks = y_cpu.shape
    uniform_acc = 1.0 / float(num_classes)
    uniform_ce = math.log(float(num_classes))
    maj_accs: List[float] = []
    marg_ces: List[float] = []
    for t in range(n_tasks):
        counts = torch.bincount(y_cpu[:, t].long(), minlength=num_classes).float()
        probs = counts / max(1.0, float(n_samples))
        maj_accs.append(float(probs.max().item()))
        # Expected CE of predicting empirical marginal distribution p_c
        nz = probs[probs > 0]
        ent = float(-(nz * nz.log()).sum().item())
        marg_ces.append(ent)
    return {
        "num_classes": int(num_classes),
        "n_samples": int(n_samples),
        "n_tasks": int(n_tasks),
        "uniform_chance_acc": float(uniform_acc),
        "uniform_ce": float(uniform_ce),
        "majority_acc_per_task": maj_accs,
        "majority_acc_max": float(max(maj_accs)),
        "marginal_ce_per_task": marg_ces,
        "marginal_ce_min": float(min(marg_ces)),
    }


def summarize_solved_metric(
    records: Sequence[Dict[str, Any]],
    key: str,
    solved_key: str = "solved",
) -> Dict[str, Any]:
    """
    Gate 1 strictly enforced: summarizes metric `key` ONLY across seeds with record[solved_key] == True.
    Unsolved seeds are counted explicitly and NEVER included in shape-metric averages!
    """
    total = len(records)
    solved_recs = [r for r in records if bool(r.get(solved_key, False))]
    vals = [
        float(r[key])
        for r in solved_recs
        if r.get(key) is not None and isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))
    ]
    if not vals:
        return {
            "n_total": int(total),
            "n_solved": int(len(solved_recs)),
            "n_unsolved": int(total - len(solved_recs)),
            "n_valid": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "iqr": None,
            "min": None,
            "max": None,
        }
    d = describe_series(vals)
    return {
        "n_total": int(total),
        "n_solved": int(len(solved_recs)),
        "n_unsolved": int(total - len(solved_recs)),
        "n_valid": int(d["n"]),
        "mean": round(d["mean"], 6),
        "sd": round(d["sd"], 6),
        "median": round(d["median"], 6),
        "iqr": round(d["iqr"], 6),
        "min": round(d["min"], 6),
        "max": round(d["max"], 6),
    }


def paired_solved_contrast(
    recs_a: Dict[int, Dict[str, Any]],
    recs_b: Dict[int, Dict[str, Any]],
    key_a: str,
    key_b: Optional[str] = None,
    require_solved: bool = True,
    tost_margin: float = 0.05,
) -> Dict[str, Any]:
    """
    Paired t-test, Wilcoxon signed-rank, Cohen's dz, and TOST over seeds present
    (and solved, if require_solved=True) in BOTH conditions A and B.
    """
    kb = key_a if key_b is None else key_b
    common_seeds = sorted(set(recs_a.keys()) & set(recs_b.keys()))
    va: List[float] = []
    vb: List[float] = []
    used_seeds: List[int] = []
    for s in common_seeds:
        ra, rb = recs_a[s], recs_b[s]
        if require_solved and not (bool(ra.get("solved", False)) and bool(rb.get("solved", False))):
            continue
        xa, xb = ra.get(key_a), rb.get(kb)
        if xa is None or xb is None:
            continue
        fa, fb = float(xa), float(xb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            continue
        va.append(fa)
        vb.append(fb)
        used_seeds.append(int(s))

    if len(va) < 2:
        # Degenerate fallback (e.g. if one condition had <2 solved seeds)
        mean_a = float(np.mean(va)) if va else 0.0
        mean_b = float(np.mean(vb)) if vb else 0.0
        return {
            "n": int(len(va)),
            "used_seeds": used_seeds,
            "mean_a": mean_a,
            "sd_a": 0.0,
            "median_a": mean_a,
            "iqr_a": 0.0,
            "mean_b": mean_b,
            "sd_b": 0.0,
            "median_b": mean_b,
            "iqr_b": 0.0,
            "mean_diff": mean_a - mean_b,
            "sd_diff": 0.0,
            "ci95": None,
            "t_stat": 0.0,
            "p_t": 1.0,
            "p_wilcoxon": 1.0,
            "cohen_dz": 0.0,
            "p_tost": 1.0,
            "equiv_margin": float(tost_margin),
            "wins_a": int(sum(1 for x, y in zip(va, vb) if x > y + 1e-12)),
            "wins_b": int(sum(1 for x, y in zip(va, vb) if y > x + 1e-12)),
            "ties": int(sum(1 for x, y in zip(va, vb) if abs(x - y) <= 1e-12)),
            "insufficient_paired_n": True,
        }

    res = paired_test_v8(va, vb, tost_margin=tost_margin)
    res["used_seeds"] = used_seeds
    res["insufficient_paired_n"] = False
    return res


def probe_cuda_peak_vram_gb(run_fn) -> Tuple[float, bool]:
    """
    Optional tiny CUDA check: runs `run_fn(torch.device('cuda'))` once to verify
    CUDA compatibility & record exact peak VRAM (GB) <= MAX_PEAK_VRAM_GB.
    """
    if not torch.cuda.is_available():
        return 0.0, True
    try:
        free_cuda()
        torch.cuda.reset_peak_memory_stats()
        run_fn(torch.device("cuda"))
        torch.cuda.synchronize()
        peak_gb = float(torch.cuda.max_memory_allocated()) / float(1024 ** 3)
        free_cuda()
        return round(peak_gb, 4), (peak_gb <= MAX_PEAK_VRAM_GB)
    except Exception:
        free_cuda()
        return 0.0, False


def write_offline_3d_html(
    out_path: Path,
    title: str,
    subtitle: str,
    scenes: List[Dict[str, Any]],
    box_half: float = 1.5,
) -> Path:
    """
    Generates a 100% self-contained, zero-CDN interactive 3D HTML5 Canvas viewer!
    Contains ZERO external links (no http:// or https://), works offline forever.

    Each scene in `scenes` is a dict:
      {
        "name": str,
        "caption": str,
        "frames": [   # 1 frame for static, T_MP frames for dynamic morphing animation!
          {
            "label": str,
            "points": [  # elements and ports
              {"x": float, "y": float, "z": float, "color": "#rrggbb",
               "size": float, "shape": "circle"|"square"|"star",
               "label": str, "tooltip": str}
            ],
            "edges": [   # [i, j, alpha, width, color] indexing into points
              [int, int, float, float, str]
            ]
          }
        ]
      }
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_json = json.dumps(sanitize_json(scenes), separators=(",", ":"))

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }}
  header {{ padding: 10px 16px; background: #1e293b; border-bottom: 1px solid #334155; }}
  header h1 {{ margin: 0 0 4px 0; font-size: 16px; color: #f8fafc; }}
  header p {{ margin: 0; font-size: 12px; color: #94a3b8; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 16px;
               background: #1e293b; border-bottom: 1px solid #334155; }}
  .tab-btn {{ background: #334155; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px;
              padding: 5px 10px; font-size: 12px; cursor: pointer; }}
  .tab-btn.active {{ background: #2563eb; border-color: #60a5fa; color: #ffffff; font-weight: 600; }}
  .anim-wrap {{ display: none; align-items: center; gap: 8px; margin-left: auto; font-size: 12px; }}
  .anim-wrap.show {{ display: flex; }}
  .stage {{ position: relative; flex: 1; overflow: hidden; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .caption-bar {{ position: absolute; left: 12px; bottom: 12px; background: rgba(15, 23, 42, 0.85);
                  border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-size: 12px;
                  max-width: 75%; pointer-events: none; }}
  .tooltip {{ position: absolute; display: none; pointer-events: none; background: rgba(15, 23, 42, 0.94);
              border: 1px solid #60a5fa; border-radius: 5px; padding: 5px 8px; font-size: 11px;
              color: #f8fafc; white-space: pre-line; z-index: 10; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>{subtitle} &nbsp;|&nbsp; Offline Zero-CDN 3D Canvas Viewer: Drag to rotate, scroll to zoom, double-click to reset.</p>
</header>
<div class="controls">
  <div id="tabs" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
  <div id="animWrap" class="anim-wrap">
    <button id="playBtn" class="tab-btn">Play</button>
    <input id="frameSlider" type="range" min="0" max="0" value="0">
    <span id="frameLabel">t=0</span>
  </div>
</div>
<div class="stage">
  <canvas id="cv"></canvas>
  <div id="caption" class="caption-bar"></div>
  <div id="tip" class="tooltip"></div>
</div>
<script>
const SCENES = {payload_json};
const BOX = {float(box_half):.3f};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const tabsEl = document.getElementById('tabs');
const animWrap = document.getElementById('animWrap');
const playBtn = document.getElementById('playBtn');
const frameSlider = document.getElementById('frameSlider');
const frameLabel = document.getElementById('frameLabel');
const captionEl = document.getElementById('caption');
const tipEl = document.getElementById('tip');

let sceneIdx = 0;
let frameIdx = 0;
let playing = false;
let playTimer = null;
let yaw = 0.65;
let pitch = 0.42;
let zoom = 1.0;
let dragging = false;
let lastX = 0, lastY = 0;
let projectedPts = [];

const BOX_VERTS = [
  [-BOX,-BOX,-BOX],[BOX,-BOX,-BOX],[BOX,BOX,-BOX],[-BOX,BOX,-BOX],
  [-BOX,-BOX,BOX],[BOX,-BOX,BOX],[BOX,BOX,BOX],[-BOX,BOX,BOX]
];
const BOX_EDGES = [
  [0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]
];

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  const r = cv.parentElement.getBoundingClientRect();
  cv.width = Math.max(300, Math.floor(r.width * dpr));
  cv.height = Math.max(240, Math.floor(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}}

function project(x, y, z, w, h) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x - sy * z;
  const z1 = sy * x + cy * z;
  const y2 = cp * y - sp * z1;
  const z2 = sp * y + cp * z1;
  const dist = 6.2;
  const scale = Math.min(w, h) * 0.25 * zoom * (dist / (dist - z2));
  return {{ sx: w * 0.5 + x1 * scale, sy: h * 0.5 - y2 * scale, depth: z2, s: scale }};
}}

function drawStar(cx, cy, r, fill) {{
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {{
    const ang = -Math.PI / 2 + i * Math.PI / 5;
    const rad = (i % 2 === 0) ? r : r * 0.45;
    const px = cx + Math.cos(ang) * rad;
    const py = cy + Math.sin(ang) * rad;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.1;
  ctx.stroke();
}}

function render() {{
  const r = cv.parentElement.getBoundingClientRect();
  const w = r.width, h = r.height;
  ctx.clearRect(0, 0, w, h);
  const sc = SCENES[sceneIdx];
  if (!sc || !sc.frames || sc.frames.length === 0) return;
  const fr = sc.frames[Math.min(frameIdx, sc.frames.length - 1)];

  // Draw bounding cube wireframe [-BOX, BOX]^3
  const bv = BOX_VERTS.map(v => project(v[0], v[1], v[2], w, h));
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.lineWidth = 1;
  for (const [i, j] of BOX_EDGES) {{
    ctx.beginPath();
    ctx.moveTo(bv[i].sx, bv[i].sy);
    ctx.lineTo(bv[j].sx, bv[j].sy);
    ctx.stroke();
  }}

  const pts = fr.points.map((p, idx) => {{
    const pr = project(p.x, p.y, p.z, w, h);
    return {{ ...p, idx, sx: pr.sx, sy: pr.sy, depth: pr.depth }};
  }});

  // Draw edges
  for (const e of (fr.edges || [])) {{
    const a = pts[e[0]], b = pts[e[1]];
    if (!a || !b) continue;
    ctx.save();
    ctx.globalAlpha = Math.max(0.08, Math.min(0.9, e[2]));
    ctx.strokeStyle = e[4] || '#94a3b8';
    ctx.lineWidth = Math.max(0.6, e[3] || 1.0);
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();
    ctx.restore();
  }}

  // Depth-sort points back-to-front
  const sorted = [...pts].sort((a, b) => a.depth - b.depth);
  projectedPts = sorted;
  for (const p of sorted) {{
    const rad = Math.max(3, (p.size || 6) * (0.82 + 0.08 * p.depth));
    if (p.shape === 'square') {{
      ctx.fillStyle = p.color;
      ctx.fillRect(p.sx - rad, p.sy - rad, rad * 2, rad * 2);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1;
      ctx.strokeRect(p.sx - rad, p.sy - rad, rad * 2, rad * 2);
    }} else if (p.shape === 'star') {{
      drawStar(p.sx, p.sy, rad * 1.35, p.color);
    }} else {{
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.fill();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }}
    if (p.label) {{
      ctx.font = 'bold 11px sans-serif';
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(p.label, p.sx + rad + 3, p.sy + 4);
    }}
  }}
  captionEl.textContent = sc.caption + (sc.frames.length > 1 ? ('  |  ' + (fr.label || ('step ' + frameIdx))) : '');
}}

function selectScene(idx) {{
  sceneIdx = idx;
  frameIdx = 0;
  stopPlay();
  document.querySelectorAll('#tabs .tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  const sc = SCENES[sceneIdx];
  if (sc && sc.frames && sc.frames.length > 1) {{
    animWrap.classList.add('show');
    frameSlider.max = String(sc.frames.length - 1);
    frameSlider.value = '0';
    frameLabel.textContent = sc.frames[0].label || 't=0';
  }} else {{
    animWrap.classList.remove('show');
  }}
  render();
}}

function stopPlay() {{
  playing = false;
  playBtn.textContent = 'Play';
  if (playTimer) {{ clearInterval(playTimer); playTimer = null; }}
}}

playBtn.addEventListener('click', () => {{
  const sc = SCENES[sceneIdx];
  if (!sc || sc.frames.length <= 1) return;
  if (playing) {{ stopPlay(); return; }}
  playing = true;
  playBtn.textContent = 'Pause';
  playTimer = setInterval(() => {{
    frameIdx = (frameIdx + 1) % sc.frames.length;
    frameSlider.value = String(frameIdx);
    frameLabel.textContent = sc.frames[frameIdx].label || ('t=' + frameIdx);
    render();
  }}, 650);
}});

frameSlider.addEventListener('input', () => {{
  stopPlay();
  frameIdx = parseInt(frameSlider.value, 10) || 0;
  const sc = SCENES[sceneIdx];
  frameLabel.textContent = (sc.frames[frameIdx] && sc.frames[frameIdx].label) || ('t=' + frameIdx);
  render();
}});

SCENES.forEach((sc, i) => {{
  const btn = document.createElement('button');
  btn.className = 'tab-btn' + (i === 0 ? ' active' : '');
  btn.textContent = sc.name;
  btn.addEventListener('click', () => selectScene(i));
  tabsEl.appendChild(btn);
}});

cv.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => {{ dragging = false; }});
window.addEventListener('mousemove', e => {{
  if (dragging) {{
    yaw += (e.clientX - lastX) * 0.01;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.01));
    lastX = e.clientX; lastY = e.clientY;
    render();
    return;
  }}
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let hit = null, bestD = 14;
  for (let i = projectedPts.length - 1; i >= 0; i--) {{
    const p = projectedPts[i];
    const d = Math.hypot(p.sx - mx, p.sy - my);
    if (d < bestD) {{ bestD = d; hit = p; }}
  }}
  if (hit && hit.tooltip) {{
    tipEl.style.display = 'block';
    tipEl.style.left = Math.min(rect.width - 220, mx + 12) + 'px';
    tipEl.style.top = Math.max(8, my - 28) + 'px';
    tipEl.textContent = hit.tooltip;
  }} else {{
    tipEl.style.display = 'none';
  }}
}});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
  render();
}}, {{ passive: false }});
cv.addEventListener('dblclick', () => {{ yaw = 0.65; pitch = 0.42; zoom = 1.0; render(); }});
window.addEventListener('resize', resize);
selectScene(0);
resize();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
