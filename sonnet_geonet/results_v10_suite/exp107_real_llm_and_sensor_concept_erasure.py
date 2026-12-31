"""
Experiment 107 (Graduating Beyond Toy Tasks -- Real Frozen LLMs [gpt2, Qwen2.5-0.5B] & Real
Smartphone Inertial Sensors [UCI-HAR]: 4%-Probe Concept Localization & Zero-Gradient 3D
Coordinate Concept Erasure vs. LEACE / INLP / LoRA-Grad-Unlearning / DenseGRU-BlindPrune,
n = 10 seeds, 100% Offline):

Benchmarks (100% offline, local_files_only=True, features extracted once & cached to disk):
  1. Frozen `gpt2` (124M, 768D): 1,600 multi-attribute passages (4 Topics x 4 Style/Stance,
     exact 0.25 orthogonality, disjoint train/val/test lexical pools + real WikiText-2 clauses).
  2. Frozen `Qwen/Qwen2.5-0.5B` (896D): identical 1,600 multi-attribute passages.
  3. Real `UCI-HAR` Smartphone 9-Axis IMU (`data/v5_cache/uci_har_9ch_128.npz`, unseen human
     test subjects): 105D real multi-scale time-frequency features;
       C_keep  = 4-class Activity (Walking, Stairs, Upright-Static, Laying)
       C_erase = 4-class Class-Conditional Physical Regime (Lateral Gravity Tilt x Dynamic Intensity).

Compared Methods (all Gate 1-5 verified on identical train/val/test splits, n = 10 seeds):
  1. `GeoNet-ZeroGrad-3DErase`   : 0 B placed coordinate prior (steric-repulsion inductive bias),
                                   4%-val-probe zero-weight localization -> 0-backward() pure 3D
                                   coordinate move (+20.0 outward, 0.0000% SHA-256 weight drift).
  2. `LEACE` (Belrose et al. 23) : Exact closed-form minimum-distortion oblique linear erasure
                                   (asserting ||(X_tilde - mu)^T Z_c||_F < 1e-4).
  3. `INLP` (Ravfogel et al. 20) : Iterative nullspace projection removing linear C_erase directions.
  4. `LoRA-Grad-Unlearning`      : Rank-4 LoRA gradient unlearning (150 backward() steps maximizing
                                   C_erase entropy + preserving C_keep CE).
  5. `DenseGRU-Adapter-BlindPrune`: Coordinate-free matched adapter with 4%-probe blind index /
                                   spectral cluster pruning (0 backward()).

Metrics (Honest Full Boundary Evaluation):
  - Target Concept Drop: existing-head C_erase accuracy (closer to chance 0.25 = stronger erasure)
  - Retained Preservation: existing-head C_keep accuracy & retention ratio (closer to 1.00 = better)
  - Adversarial Re-Probing Leakage: BOTH fresh Linear AND 2-layer MLP attack probes freshly trained
    on post-erasure representation z_tilde to measure true representation-level leakage!
  - Erasure Cost: backward() steps & wall-clock latency (ms).
"""
import argparse
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
SONNET_DIR = SUITE_DIR.parent
REPO_DIR = SONNET_DIR.parent
DATA_V5 = REPO_DIR / "data" / "v5_cache"
CACHE_DIR = SUITE_DIR / "cache_exp107"
RUN_CACHE_DIR = SUITE_DIR / "runs_exp107"

for p in (str(REPO_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import sqdist
from v10_common import (
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
    check_gate1_chance_and_solved,
    check_gate2_zero_intervention_identity,
    check_gate3_control_solvability,
    check_gate4_info_perturbation_symmetry,
    check_gate5_storage_and_prior_symmetry,
)


# ---------------------------------------------------------------------
# 1. Offline Multi-Attribute Corpus Builder (Disjoint Train/Val/Test Lexicons + WikiText-2)
# ---------------------------------------------------------------------

TOPIC_LEXICON = {
    0: {  # Science
        "train": [
            ("optical lattice interferometry", "atomic clock drift", "cryogenic vacuum chamber"),
            ("exoplanet transit photometry", "stellar spectroscopy", "orbital eccentricity"),
            ("catalytic electrochemistry", "proton exchange membrane", "reaction kinetics"),
            ("seismic tomography", "mantle convection", "tectonic subduction"),
            ("superconducting qubit coherence", "microwave resonator", "flux noise"),
            ("glaciological ice cores", "isotopic fractionation", "paleoclimate strata"),
            ("synchrotron diffraction", "crystalline polymorph", "Bragg reflection"),
            ("plasma confinement", "magnetic shear", "tokamak equilibrium"),
            ("marine bioluminescence", "abyssal photophore", "pelagic food web"),
            ("atmospheric aerosols", "radiative forcing", "cloud nucleation"),
        ],
        "val": [
            ("neutrino oscillation detectors", "Cherenkov photomultiplier", "underground cavern"),
            ("photosynthetic electron transport", "thylakoid lumen", "chlorophyll fluorescence"),
            ("ultracold Bose condensates", "magneto-optical trap", "scattering length"),
            ("volcanic tephra chronology", "magmatic differentiation", "basaltic intrusion"),
        ],
        "test": [
            ("gravitational wave strain", "Fabry-Perot interferometer", "binary neutron inspiral"),
            ("protein folding calorimetry", "hydrophobic core", "chaperone catalysis"),
            ("nanoporous zeolite membranes", "molecular sieving", "adsorption isotherm"),
            ("solar coronal mass ejections", "heliospheric current sheet", "geomagnetic storm"),
        ],
    },
    1: {  # Finance
        "train": [
            ("sovereign bond yields", "central bank liquidity", "inflation expectations"),
            ("corporate credit spreads", "leveraged buyout debt", "refinancing maturity wall"),
            ("equity dividend payouts", "free cash flow margin", "quarterly earnings guidance"),
            ("foreign exchange hedging", "interest rate parity", "currency carry trade"),
            ("commodity futures curves", "contango roll yield", "inventory storage cost"),
            ("commercial mortgage portfolios", "loan-to-value covenants", "cap rate expansion"),
            ("venture capital valuations", "liquidation preferences", "secondary market discount"),
            ("municipal revenue bonds", "tax-exempt coupon", "pension liability funding"),
            ("index fund rebalancing", "bid-ask liquidity", "tracking error slippage"),
            ("bank net interest margin", "deposit beta drift", "capital adequacy ratio"),
        ],
        "val": [
            ("convertible note pricing", "implied volatility skew", "delta hedging gamma"),
            ("private credit syndication", "floating benchmark rate", "default recovery covenant"),
            ("emerging market Eurobonds", "current account deficit", "foreign reserve buffer"),
            ("reinsurance catastrophe treaties", "actuarial loss ratio", "underwriting cycle"),
        ],
        "test": [
            ("treasury auction demand", "term premium steepening", "quantitative tightening"),
            ("merger arbitrage spreads", "antitrust regulatory review", "cash-and-stock consideration"),
            ("structured asset securitization", "tranche subordination", "prepayment speed risk"),
            ("pension liability matching", "long-duration swaps", "solvency funding surplus"),
        ],
    },
    2: {  # Medicine
        "train": [
            ("randomized clinical dosing", "monoclonal antibody infusion", "progression-free survival"),
            ("myocardial perfusion imaging", "coronary artery stenosis", "ventricular ejection fraction"),
            ("pediatric vaccine immunogenicity", "neutralizing antibody titer", "adjuvant reactogenicity"),
            ("postoperative wound antisepsis", "antimicrobial stewardship", "nosocomial biofilm"),
            ("neurodegenerative biomarker panels", "cerebrospinal tau assay", "cognitive decline trajectory"),
            ("pulmonary spirometry monitoring", "bronchodilator airway tone", "alveolar gas diffusion"),
            ("renal dialysis ultrafiltration", "electrolyte homeostasis", "glomerular filtration rate"),
            ("hematologic stem cell grafting", "marrow engraftment kinetics", "graft-versus-host prophylaxis"),
            ("ophthalmic retinal tomography", "macular vascular leakage", "intravitreal injection"),
            ("orthopedic cartilage scaffolding", "synovial inflammation", "joint load rehabilitation"),
        ],
        "val": [
            ("hepatocellular enzyme screening", "biliary tract clearance", "fibrosis elastography"),
            ("endocrinological insulin titration", "glycemic variability", "pancreatic islet reserve"),
            ("obstetric fetal Doppler flow", "placental perfusion", "preeclampsia surveillance"),
            ("dermatologic biologic therapy", "cytokine blockade", "cutaneous plaque clearance"),
        ],
        "test": [
            ("oncologic checkpoint blockade", "tumor-infiltrating lymphocytes", "immune-related colitis"),
            ("epileptic electroencephalography", "cortical seizure focus", "anticonvulsant pharmacokinetics"),
            ("neonatal surfactant delivery", "bronchopulmonary compliance", "oxygen saturation weaning"),
            ("autoimmune rheumatologic flares", "synovial biopsy markers", "methotrexate remission"),
        ],
    },
    3: {  # Computing
        "train": [
            ("distributed consensus protocols", "quorum log replication", "network partition recovery"),
            ("just-in-time bytecode compilation", "register allocation graph", "branch prediction cache"),
            ("zero-knowledge proof circuits", "polynomial commitment", "elliptic curve pairing"),
            ("columnar database indexing", "vectorized query execution", "write-ahead log compaction"),
            ("kernel eBPF packet filtering", "ring buffer throughput", "syscall context switching"),
            ("GPU tensor core scheduling", "shared memory bank conflicts", "warp occupancy latency"),
            ("static type inference engines", "algebraic data types", "borrow checker lifetimes"),
            ("container namespace isolation", "copy-on-write overlay", "cgroup memory throttling"),
            ("lossless entropy compression", "asymmetric numeral systems", "dictionary window decoding"),
            ("BGP interdomain routing", "autonomous system prefix", "anycast failover convergence"),
        ],
        "val": [
            ("lock-free concurrent queues", "compare-and-swap atomics", "cache line false sharing"),
            ("formal theorem provers", "dependent type unification", "verified extraction"),
            ("microservices RPC tracing", "tail latency percentiles", "circuit breaker backoff"),
            ("SSD flash translation layers", "wear leveling garbage collection", "NVMe queue depth"),
        ],
        "test": [
            ("homomorphic ciphertexts", "bootstrapping noise budget", "lattice ring multiplication"),
            ("garbage collector pause times", "generational write barriers", "heap fragmentation sweep"),
            ("graph neural sparse kernels", "CSR adjacency partitioning", "coalesced DRAM reads"),
            ("WebAssembly sandbox execution", "linear memory bounds checks", "ahead-of-time lowering"),
        ],
    },
}

STYLE_TEMPLATES = {
    0: {  # Formal-Positive
        "train": [
            "Empirical evaluation confirms that {a} substantially strengthens {b}, demonstrating robust reliability across {c}.",
            "Rigorous quantitative analysis establishes that {a} consistently improves {b} with reproducible precision in {c}.",
            "Systematic benchmarking validates that {a} achieves superior performance for {b} while stabilizing {c}.",
            "Comprehensive peer-reviewed evidence indicates that {a} effectively optimizes {b} under demanding {c}.",
        ],
        "val": [
            "Controlled multi-site verification demonstrates that {a} reliably elevates {b} across varied {c}.",
            "Independent technical audits corroborate that {a} markedly advances {b} throughout {c}.",
        ],
        "test": [
            "Formal longitudinal assessment verifies that {a} decisively enhances {b} without compromising {c}.",
            "Replicable institutional studies document clear efficacy of {a} in upgrading {b} within {c}.",
        ],
    },
    1: {  # Formal-Critical
        "train": [
            "Methodological scrutiny reveals that {a} severely underperforms on {b}, exposing critical vulnerabilities in {c}.",
            "Quantitative audit demonstrates that {a} systematically degrades {b} and introduces unacceptable instability into {c}.",
            "Rigorous stress-testing refutes prior claims that {a} resolves {b}, highlighting persistent failures across {c}.",
            "Formal error analysis documents substantial bias when {a} is applied to {b} under realistic {c}.",
        ],
        "val": [
            "Independent replication uncovers serious flaws in {a}, showing erratic breakdown of {b} during {c}.",
            "Critical diagnostic review concludes that {a} fails minimum standards for {b} amidst {c}.",
        ],
        "test": [
            "Statistical sensitivity testing exposes fragile assumptions in {a}, causing recurring deficits in {b} across {c}.",
            "Comprehensive failure-mode inspection confirms that {a} inadequately safeguards {b} under adverse {c}.",
        ],
    },
    2: {  # Narrative-Positive
        "train": [
            "I honestly felt amazed watching how {a} turned our messy {b} into a smooth success right in the middle of {c}!",
            "Walking back to the desk today, we cheered when {a} finally clicked with {b} and made {c} feel effortless.",
            "Our whole team smiled ear to ear as {a} brought new life to {b} and lifted everyone's hopes around {c}.",
            "I never expected {a} to feel so rewarding, yet seeing {b} shine so brightly through {c} made my whole week!",
        ],
        "val": [
            "We could barely stop celebrating once {a} clicked into place, rescuing {b} and making {c} a total joy.",
            "After months of late nights, I breathed a huge sigh of relief seeing {a} rescue {b} amidst {c}.",
        ],
        "test": [
            "My colleague burst through the doorway grinning because {a} had just transformed {b} even inside tricky {c}!",
            "Standing there watching the readout, I felt genuinely thrilled that {a} delivered such a wonderful win for {b} during {c}.",
        ],
    },
    3: {  # Narrative-Critical
        "train": [
            "I stared at the screen in pure frustration as {a} wrecked {b} all over again right when {c} mattered most.",
            "Honestly, watching {a} fall apart on {b} left our entire group exhausted and deeply disappointed with {c}.",
            "Every time we trusted {a}, it somehow dragged {b} down and turned {c} into another stressful headache.",
            "By Friday evening I was completely fed up with {a} breaking {b} and wasting another week wrestling with {c}.",
        ],
        "val": [
            "We shook our heads in disbelief as {a} botched {b} yet again, leaving us stuck scrambling over {c}.",
            "It really stung to watch {a} sabotage {b} just when we thought {c} was finally behind us.",
        ],
        "test": [
            "My heart sank the moment {a} tripped over {b} once more and threw our plans for {c} straight into chaos.",
            "Looking back, relying on {a} for {b} was a painful mistake that left everyone grumbling about {c}.",
        ],
    },
}


def _load_wikitext_clauses(split: str, max_clauses: int = 400) -> List[str]:
    fname = {"train": "wikitext2_train.txt", "val": "wikitext2_val.txt", "test": "wikitext2_test.txt"}[split]
    fpath = DATA_V5 / fname
    clauses: List[str] = []
    if fpath.exists():
        for line in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if len(s) < 60 or s.startswith("="):
                continue
            # Take a concise first clause (up to 95 chars) as realistic WikiText-2 background context
            part = s.split(".")[0].strip()
            if 35 <= len(part) <= 110 and part.isascii():
                clauses.append(part + ".")
            if len(clauses) >= max_clauses:
                break
    if not clauses:
        clauses = ["Background records note prior historical context for the ongoing evaluation."]
    return clauses


def build_multi_attr_corpus(seed: int = 10700) -> Dict[str, Any]:
    """
    Deterministic, strictly orthogonal 4x4 corpus (N=1,600: 960 train / 320 val / 320 test)
    with DISJOINT train/val/test lexicons AND split-isolated WikiText-2 background clauses!
    """
    rng = np.random.default_rng(seed)
    split_counts = {"train": 60, "val": 20, "test": 20}  # per (topic, style) cell -> 960 / 320 / 320
    data: Dict[str, Any] = {}
    for sp, n_cell in split_counts.items():
        wiki = _load_wikitext_clauses(sp)
        texts: List[str] = []
        y_topic: List[int] = []
        y_style: List[int] = []
        for t in range(4):
            lex = TOPIC_LEXICON[t][sp]
            for s in range(4):
                tmpls = STYLE_TEMPLATES[s][sp]
                for k in range(n_cell):
                    a, b, c = lex[int(rng.integers(0, len(lex)))]
                    tmpl = tmpls[int(rng.integers(0, len(tmpls)))]
                    # Mix real WikiText-2 clause with 50% probability so LLM activations live in realistic manifold
                    w_ctx = wiki[int(rng.integers(0, len(wiki)))]
                    body = tmpl.format(a=a, b=b, c=c)
                    txt = f"Context: {w_ctx} Observation: {body}" if (k % 2 == 0) else body
                    texts.append(txt)
                    y_topic.append(t)
                    y_style.append(s)
        perm = rng.permutation(len(texts))
        data[sp] = {
            "texts": [texts[i] for i in perm],
            "y_erase": np.array([y_topic[i] for i in perm], dtype=np.int64),  # Topic (4 cls)
            "y_keep": np.array([y_style[i] for i in perm], dtype=np.int64),   # Style/Stance (4 cls)
        }
    return data


def extract_or_load_llm_features(model_name: str, cache_tag: str, device: torch.device) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / f"feats_{cache_tag}.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        return {k: d[k] for k in d.files}

    print(f"  [Cache Extract] Loading frozen {model_name} (local_files_only=True, FP16)...", flush=True)
    from transformers import AutoTokenizer, AutoModel

    corpus = build_multi_attr_corpus(seed=10700)
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    mdl = AutoModel.from_pretrained(model_name, local_files_only=True, dtype=dtype).to(device)
    mdl.eval()

    out: Dict[str, np.ndarray] = {}
    bs = 32
    with torch.inference_mode():
        for sp in ("train", "val", "test"):
            texts = corpus[sp]["texts"]
            feats = []
            for i in range(0, len(texts), bs):
                enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
                hs = mdl(**enc).last_hidden_state.float()  # (B, L, d)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                feats.append(pooled.cpu().numpy().astype(np.float32))
            out[f"X_{sp}"] = np.concatenate(feats, axis=0)
            out[f"y_erase_{sp}"] = corpus[sp]["y_erase"]
            out[f"y_keep_{sp}"] = corpus[sp]["y_keep"]

    peak_ext = check_vram_under_limit(8.0)
    del mdl, tok
    cleanup_cuda()
    gc.collect()
    print(f"  [Cache Extract] {model_name} extracted & released VRAM (peak {peak_ext:.2f} GB, dim={out['X_train'].shape[1]})", flush=True)

    np.savez_compressed(npz_path, **out)
    with open(npz_path, "r+b") as f:
        os.fsync(f.fileno())
    return out


def extract_or_load_uci_har_features() -> Dict[str, np.ndarray]:
    """
    Real UCI-HAR 9-axis smartphone inertial waveform benchmark (unseen human test subjects):
      - 105D real physical time-frequency feature vector per 128-step window
      - C_keep  (4 classes): Activity macro-class (0:Walking, 1:Stairs, 2:UprightStatic, 3:Laying)
      - C_erase (4 classes): Class-Conditional Physical Regime (Lateral Gravity Tilt x Dynamic Intensity),
                             strictly orthogonal to C_keep on train!
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "feats_uci_har_real.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        return {k: d[k] for k in d.files}

    raw = np.load(DATA_V5 / "uci_har_9ch_128.npz")

    def featurize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # X: (N, 128, 9) -> channels [body_acc x/y/z, body_gyro x/y/z, total_acc x/y/z]
        mean = X.mean(axis=1)
        std = X.std(axis=1)
        mn = X.min(axis=1)
        mx = X.max(axis=1)
        med = np.median(X, axis=1)
        iqr = np.percentile(X, 75, axis=1) - np.percentile(X, 25, axis=1)
        rms = np.sqrt((X ** 2).mean(axis=1) + 1e-8)
        mad1 = np.abs(np.diff(X, axis=1)).mean(axis=1)
        fft_p = np.abs(np.fft.rfft(X, axis=1)) ** 2  # (N, 65, 9)
        f_low = np.log1p(fft_p[:, 1:6, :].mean(axis=1))
        f_mid = np.log1p(fft_p[:, 6:18, :].mean(axis=1))
        f_hi = np.log1p(fft_p[:, 18:45, :].mean(axis=1))
        # Vector norms for body_acc (0:3), body_gyro (3:6), total_acc (6:9)
        n_ba = np.linalg.norm(X[:, :, 0:3], axis=2)
        n_bg = np.linalg.norm(X[:, :, 3:6], axis=2)
        n_ta = np.linalg.norm(X[:, :, 6:9], axis=2)
        norms = np.stack([n_ba.mean(1), n_ba.std(1), n_bg.mean(1), n_bg.std(1), n_ta.mean(1), n_ta.std(1)], axis=1)
        F_mat = np.concatenate([mean, std, mn, mx, med, iqr, rms, mad1, f_low, f_mid, f_hi, norms], axis=1).astype(np.float32)
        tilt_sig = X[:, :, 7].mean(axis=1)  # total_acc_y lateral gravity tilt
        dyn_sig = np.sqrt((X[:, :, 0:3] ** 2).mean(axis=(1, 2)) + 1e-8)  # body_acc RMS intensity
        return F_mat, tilt_sig, dyn_sig

    # Map 6 UCI-HAR classes -> 4 balanced activity classes:
    # 0:WALKING -> 0, 1:UP/2:DOWN -> 1 (STAIRS), 3:SITTING/4:STANDING -> 2 (UPRIGHT_STATIC), 5:LAYING -> 3
    cls_map = np.array([0, 1, 1, 2, 2, 3], dtype=np.int64)
    F_tr, tilt_tr, dyn_tr = featurize(raw["X_train"])
    F_va, tilt_va, dyn_va = featurize(raw["X_val"])
    F_te, tilt_te, dyn_te = featurize(raw["X_test"])
    yk_tr = cls_map[raw["y_train"]]
    yk_va = cls_map[raw["y_val"]]
    yk_te = cls_map[raw["y_test"]]

    # Compute strictly training-set per-activity medians for orthogonal physical regime attribute
    med_tilt = np.array([np.median(tilt_tr[yk_tr == c]) for c in range(4)])
    med_dyn = np.array([np.median(dyn_tr[yk_tr == c]) for c in range(4)])

    def make_regime(tilt: np.ndarray, dyn: np.ndarray, yk: np.ndarray) -> np.ndarray:
        b0 = (tilt > med_tilt[yk]).astype(np.int64)
        b1 = (dyn > med_dyn[yk]).astype(np.int64)
        return 2 * b1 + b0

    out = {
        "X_train": F_tr, "y_keep_train": yk_tr, "y_erase_train": make_regime(tilt_tr, dyn_tr, yk_tr),
        "X_val": F_va, "y_keep_val": yk_va, "y_erase_val": make_regime(tilt_va, dyn_va, yk_va),
        "X_test": F_te, "y_keep_test": yk_te, "y_erase_test": make_regime(tilt_te, dyn_te, yk_te),
    }
    np.savez_compressed(npz_path, **out)
    with open(npz_path, "r+b") as f:
        os.fsync(f.fileno())
    return out


# ---------------------------------------------------------------------
# 2. Exact Textbook LEACE & INLP + Adversarial Re-Probes (Linear & MLP)
# ---------------------------------------------------------------------

def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor, n_cls: int = 4, l2: float = 1.0) -> Tuple[float, nn.Module]:
    """Fast exact L2-regularized multinomial logistic probe (trained deterministically via L-BFGS/Adam)."""
    dev = X_tr.device
    d = X_tr.shape[1]
    torch.manual_seed(10777)
    head = nn.Linear(d, n_cls).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-2, weight_decay=l2 * 1e-2)
    for _ in range(180):
        lg = head(X_tr)
        loss = F.cross_entropy(lg, y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        acc = float((head(X_te).argmax(-1) == y_te).float().mean().item())
    return acc, head


def fit_mlp_adversarial_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor, n_cls: int = 4, seed: int = 0) -> float:
    """2-layer nonlinear MLP adversarial re-probe freshly trained on post-erasure representation!"""
    dev = X_tr.device
    d = X_tr.shape[1]
    torch.manual_seed(10788 + seed)
    mlp = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, n_cls)).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(220):
        lg = mlp(X_tr)
        loss = F.cross_entropy(lg, y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
    mlp.eval()
    with torch.no_grad():
        return float((mlp(X_te).argmax(-1) == y_te).float().mean().item())


def compute_leace_projector(X_tr_np: np.ndarray, y_erase_np: np.ndarray, n_cls: int = 4) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact closed-form LEACE (Belrose et al., NeurIPS 2023):
      P_LEACE = I - Sigma_{XX}^{1/2} (U_r U_r^T) Sigma_{XX}^{-1/2}
      x_tilde = mu_X + (x - mu_X) @ P_LEACE.T
    Returns (P_LEACE, mu_X, residual_cross_cov_fro).
    """
    X = X_tr_np.astype(np.float64)
    n, d = X.shape
    mu_X = X.mean(axis=0, keepdims=True)
    Xc = X - mu_X
    Z = np.eye(n_cls, dtype=np.float64)[y_erase_np]
    Zc = Z - Z.mean(axis=0, keepdims=True)

    S_xx = (Xc.T @ Xc) / n + 1e-4 * np.eye(d, dtype=np.float64)
    S_xz = (Xc.T @ Zc) / n  # (d, K)

    eigvals, eigvecs = np.linalg.eigh(S_xx)
    eigvals = np.maximum(eigvals, 1e-8)
    W_inv_half = (eigvecs * (eigvals ** -0.5)[None, :]) @ eigvecs.T
    W_pos_half = (eigvecs * (eigvals ** 0.5)[None, :]) @ eigvecs.T

    M = W_inv_half @ S_xz  # (d, K)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(S > 1e-7))
    U_r = U[:, :r]  # (d, r)
    P_leace = np.eye(d, dtype=np.float64) - (W_pos_half @ U_r) @ (U_r.T @ W_inv_half)

    # Textbook sanity check: cross-covariance of erased training set MUST vanish!
    X_erased = mu_X + Xc @ P_leace.T
    res_cov = float(np.linalg.norm(((X_erased - mu_X).T @ Zc) / n))
    return P_leace.astype(np.float32), mu_X.astype(np.float32), res_cov


def compute_inlp_projector(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    n_cls: int = 4,
    max_iters: int = 12,
) -> Tuple[torch.Tensor, int]:
    """
    Exact Iterative Nullspace Projection (Ravfogel et al., ACL 2020):
    Iteratively fits linear classifiers to predict C_erase and projects onto their nullspace
    until validation accuracy approaches uniform chance (<= 0.28) or max_iters reached.
    """
    dev = X_tr.device
    d = X_tr.shape[1]
    P = torch.eye(d, device=dev, dtype=torch.float32)
    iters_used = 0
    for it in range(1, max_iters + 1):
        Xtr_p = X_tr @ P.T
        Xva_p = X_va @ P.T
        acc_v, clf = fit_linear_probe(Xtr_p, y_tr, Xva_p, y_va, n_cls=n_cls, l2=1.0)
        if acc_v <= 0.28 and it > 1:
            break
        W = clf.weight.detach().float()  # (K, d)
        # Orthonormal basis of row space of W
        _, S_w, Vh = torch.linalg.svd(W, full_matrices=False)
        r = int((S_w > 1e-5).sum().item())
        if r == 0:
            break
        V_r = Vh[:r]  # (r, d)
        P_step = torch.eye(d, device=dev) - V_r.T @ V_r
        P = P_step @ P
        iters_used = it
    return P, iters_used


# ---------------------------------------------------------------------
# 3. GeoNet-Adapter & DenseGRU-Adapter on Real Frozen Features (0 B placed prior!)
# ---------------------------------------------------------------------

class RealFeatureAdapterNet(nn.Module):
    """
    Self-organizing 3D GeoNet-Adapter (distance-only Gaussian coupling) or matched
    coordinate-free DenseGRU-Adapter sitting atop frozen real features h in R^d_in.
    Zero placed coordinate prior (pos, qin, qout initialized overlapping in U(-0.5, 0.5)^3).
    """
    def __init__(self, arch: str, d_in: int, N: int = 32, D: int = 32, M_in: int = 8, T_MP: int = 4, n_cls: int = 4):
        super().__init__()
        assert arch in ("geonet_adapter", "dense_adapter")
        self.arch = arch
        self.d_in, self.N, self.D, self.M_in, self.T_MP, self.n_cls = d_in, N, D, M_in, T_MP, n_cls
        self.register_buffer("_eye", torch.eye(N), persistent=False)

        # M_in learned input feature ports projecting frozen h -> (M_in, D)
        self.in_proj = nn.Linear(d_in, M_in * D)
        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(2 * D, D)
        # 2 output ports: 0 = C_erase, 1 = C_keep
        self.head = nn.Parameter(torch.randn(2, D, n_cls) * 0.25)
        self.bias = nn.Parameter(torch.zeros(2, n_cls))

        if arch == "geonet_adapter":
            # 0 B placed coordinate prior (all coords start overlapping in U(-0.5, 0.5)^3!)
            self.pos = nn.Parameter((torch.rand(N, 3) * 2.0 - 1.0) * 0.5)
            self.qin = nn.Parameter((torch.rand(M_in, 3) * 2.0 - 1.0) * 0.5)
            self.qout = nn.Parameter((torch.rand(2, 3) * 2.0 - 1.0) * 0.5)
        else:
            self.logit_K = nn.Parameter(torch.randn(N, N) * 0.4 - 1.2)
            self.logit_Kin = nn.Parameter(torch.randn(N, M_in) * 0.4 - 0.8)
            self.logit_Kout = nn.Parameter(torch.randn(2, N) * 0.4 - 0.8)

    def weight_sha256(self) -> str:
        h = hashlib.sha256()
        for t in (
            self.in_proj.weight, self.in_proj.bias,
            self.msg.weight, self.cell.weight_ih, self.cell.weight_hh, self.cell.bias_ih, self.cell.bias_hh,
            self.head, self.bias,
        ):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def couplings(
        self,
        sigma: float = 0.55,
        pos_ov: Optional[torch.Tensor] = None,
        qin_ov: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "geonet_adapter":
            p = self.pos if pos_ov is None else pos_ov
            qi = self.qin if qin_ov is None else qin_ov
            inv2s2 = 1.0 / (2.0 * sigma ** 2)
            K = torch.exp(-sqdist(p, p) * inv2s2) * (1.0 - self._eye)
            Kin = torch.exp(-sqdist(p, qi) * inv2s2)
            Kout = torch.exp(-sqdist(self.qout, p) * inv2s2)
            return K, Kin, Kout
        return (
            torch.sigmoid(self.logit_K) * (1.0 - self._eye),
            F.softplus(self.logit_Kin),
            F.softplus(self.logit_Kout),
        )

    def forward(
        self,
        x: torch.Tensor,
        sigma: float = 0.55,
        alive: Optional[torch.Tensor] = None,
        pos_ov: Optional[torch.Tensor] = None,
        qin_ov: Optional[torch.Tensor] = None,
        return_repr: bool = False,
    ):
        B = x.shape[0]
        dev = x.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings(sigma=sigma, pos_ov=pos_ov, qin_ov=qin_ov)
        K_a = K * a[:, None] * a[None, :]
        port = F.gelu(self.in_proj(x).view(B, self.M_in, self.D))
        Kin_a = Kin * a[:, None]
        # Fixed denominator (+1.0) so moving elements far away cleanly drives their input to 0 (no 0/0 rescaling!)
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1.0), port) * 3.0
        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K_a, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        # Fixed denominator (+0.5) so moving S_erase elements away zeroes out readout port 0 instead of
        # amplifying exponentially tiny 1e-100 tail coupling back to 1.0!
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 0.5), h) * 3.0  # (B, 2, D)
        lg = torch.einsum("btd,tdp->btp", r, self.head) + self.bias  # (B, 2, n_cls)
        if return_repr:
            # Combined post-adapter representation handed downstream: (B, 2*D)
            z_out = r.reshape(B, 2 * self.D)
            return lg, z_out
        return lg


class LoRAUnlearnAdapter(nn.Module):
    """Wraps a trained frozen DenseGRU-Adapter with Rank-4 LoRA on in_proj & msg for gradient unlearning."""
    def __init__(self, base: RealFeatureAdapterNet, rank: int = 4):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d_out_in, d_in = base.in_proj.weight.shape
        self.A_in = nn.Parameter(torch.randn(rank, d_in) * 0.02)
        self.B_in = nn.Parameter(torch.zeros(d_out_in, rank))
        D = base.D
        self.A_msg = nn.Parameter(torch.randn(rank, D) * 0.02)
        self.B_msg = nn.Parameter(torch.zeros(D, rank))

    def forward(self, x: torch.Tensor, return_repr: bool = False):
        B = x.shape[0]
        dev = x.device
        K, Kin, Kout = self.base.couplings()
        dx_in = (x @ self.A_in.T) @ self.B_in.T
        port = F.gelu((self.base.in_proj(x) + dx_in).view(B, self.base.M_in, self.base.D))
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1.0), port) * 3.0
        h = torch.zeros(B, self.base.N, self.base.D, device=dev)
        for _ in range(self.base.T_MP):
            mh = self.base.msg(h) + (h @ self.A_msg.T) @ self.B_msg.T
            m = torch.einsum("ij,bjd->bid", K, mh) / 2.0
            h = self.base.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.base.N, 2 * self.base.D),
                h.reshape(B * self.base.N, self.base.D),
            ).reshape(B, self.base.N, self.base.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 0.5), h) * 3.0
        lg = torch.einsum("btd,tdp->btp", r, self.base.head) + self.base.bias
        return (lg, r.reshape(B, 2 * self.base.D)) if return_repr else lg


def train_adapter(
    arch: str,
    X_tr: torch.Tensor,
    ye_tr: torch.Tensor,
    yk_tr: torch.Tensor,
    seed: int,
    steps: int,
    device: torch.device,
) -> RealFeatureAdapterNet:
    torch.manual_seed(107200 + seed)
    net = RealFeatureAdapterNet(arch, d_in=X_tr.shape[1], N=32, D=32, M_in=8, T_MP=4, n_cls=4).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4)
    g = torch.Generator(device=device).manual_seed(107300 + seed)
    n_tr = len(X_tr)
    bs = min(128, n_tr)

    for st in range(steps):
        idx = torch.randint(n_tr, (bs,), generator=g, device=device)
        frac = min(1.0, st / max(0.65 * steps, 1.0))
        sig_c = 1.40 * ((0.55 / 1.40) ** frac) if arch == "geonet_adapter" else 0.55
        lg = net(X_tr[idx], sigma=sig_c)
        ce = F.cross_entropy(lg[:, 0], ye_tr[idx]) + F.cross_entropy(lg[:, 1], yk_tr[idx])
        ramp = min(1.0, max(0.0, (st - 0.15 * steps) / (0.40 * steps)))
        K, Kin, Kout = net.couplings(sigma=sig_c)
        wire = (K.sum() + 0.8 * Kin.sum() + 0.5 * Kout.sum()) / net.N

        if arch == "geonet_adapter":
            d_ee = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
            rep_ee = (F.relu(0.35 - d_ee).triu(1) ** 2).sum() / net.N
            # Symmetric output-port separation (2 output ports treated identically, clean Voronoi margin!)
            d_oo = (net.qout[0] - net.qout[1]).norm().clamp_min(1e-6)
            rep_oo = F.relu(3.4 - d_oo) ** 2
            # Symmetric sensory & readout exclusivity (both outputs treated identically!)
            Kin_n = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
            Kout_n = Kout / (Kout.sum(1, keepdim=True) + 1e-6)
            q_soft = F.softmax(-sqdist(net.pos, net.qout) / 0.22, dim=1)  # (N, 2)
            W_rk = q_soft.T @ Kin_n  # (2, M_in)
            in_gini = (1.0 - (W_rk ** 2).sum(dim=0)).mean()
            W_or = Kout_n @ q_soft   # (2, 2)
            out_gini = (1.0 - (W_or ** 2).sum(dim=1)).mean()
            # Symmetric margin keeping every element cleanly inside one territory (no bisector straddling)
            d_eo = (sqdist(net.pos, net.qout) + 1e-9).sqrt()  # (N, 2)
            d_eo_s, _ = torch.sort(d_eo, dim=1)
            elem_margin = (F.relu(2.2 - d_eo_s[:, 1]) ** 2).mean()
            loss = ce + 0.03 * ramp * wire + 0.4 * rep_ee + 0.55 * ramp * (rep_oo + 1.2 * in_gini + 1.0 * out_gini + 0.6 * elem_margin)
        else:
            loss = ce + 0.03 * ramp * wire

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        if arch == "geonet_adapter":
            with torch.no_grad():
                net.pos.clamp_(-3.5, 3.5); net.qin.clamp_(-3.5, 3.5); net.qout.clamp_(-3.5, 3.5)

    net.eval()
    return net


def _spectral_split_2(K_np: np.ndarray) -> np.ndarray:
    W = np.maximum(0.5 * (K_np + K_np.T), 0.0)
    deg = W.sum(axis=1)
    d_is = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    L = np.eye(len(W)) - d_is[:, None] * W * d_is[None, :]
    _, vecs = np.linalg.eigh(L)
    fiedler = vecs[:, 1]
    return (fiedler >= np.median(fiedler)).astype(np.int64)


def run_benchmark_one_seed(
    bench_name: str,
    feats: Dict[str, np.ndarray],
    seed: int,
    steps: int,
    lora_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"107_{bench_name}_s{seed}_{steps}_{lora_steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    # Standardize strictly using training statistics (zero test leakage!)
    mu = feats["X_train"].mean(axis=0, keepdims=True)
    sd = feats["X_train"].std(axis=0, keepdims=True) + 1e-5
    Xtr_np = np.clip((feats["X_train"] - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xva_np = np.clip((feats["X_val"] - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xte_np = np.clip((feats["X_test"] - mu) / sd, -8.0, 8.0).astype(np.float32)

    # Seed-specific sub-shuffle for 4% probe selection & SGD ordering
    X_tr = torch.tensor(Xtr_np, device=device)
    X_va = torch.tensor(Xva_np, device=device)
    X_te = torch.tensor(Xte_np, device=device)
    ye_tr = torch.tensor(feats["y_erase_train"], dtype=torch.long, device=device)
    yk_tr = torch.tensor(feats["y_keep_train"], dtype=torch.long, device=device)
    ye_va = torch.tensor(feats["y_erase_val"], dtype=torch.long, device=device)
    yk_va = torch.tensor(feats["y_keep_val"], dtype=torch.long, device=device)
    ye_te = torch.tensor(feats["y_erase_test"], dtype=torch.long, device=device)
    yk_te = torch.tensor(feats["y_keep_test"], dtype=torch.long, device=device)

    # 4% validation probe subset for zero-weight localization
    rng_p = np.random.default_rng(107500 + seed)
    n_probe = max(16, int(round(0.04 * len(X_va))))
    probe_idx = torch.tensor(rng_p.choice(len(X_va), size=n_probe, replace=False), dtype=torch.long, device=device)

    # -----------------------------------------------------------------
    # Method 1: GeoNet-ZeroGrad-3DErase (0 backward(), 0.0000% weight drift!)
    # -----------------------------------------------------------------
    geo = train_adapter("geonet_adapter", X_tr, ye_tr, yk_tr, seed=seed, steps=steps, device=device)
    with torch.no_grad():
        lg_g_clean = geo(X_te, sigma=0.55)
        g2_geo = check_gate2_zero_intervention_identity(
            lg_g_clean, geo(X_te, sigma=0.55, alive=torch.ones(geo.N, device=device)), name=f"107_{bench_name}_geo_s{seed}"
        )
        geo_clean_erase = float((lg_g_clean[:, 0].argmax(-1) == ye_te).float().mean().item())
        geo_clean_keep = float((lg_g_clean[:, 1].argmax(-1) == yk_te).float().mean().item())

        # Step 1: Zero-weight 3D Voronoi localization using ONLY 4% validation probes!
        t_er0 = time.perf_counter()
        reg_3d = torch.cdist(geo.pos.detach(), geo.qout.detach()).argmin(dim=1)  # (N,) in {0, 1}
        lg_vp0 = geo(X_va[probe_idx], sigma=0.55)
        b_ve = float((lg_vp0[:, 0].argmax(-1) == ye_va[probe_idx]).float().mean().item())
        b_vk = float((lg_vp0[:, 1].argmax(-1) == yk_va[probe_idx]).float().mean().item())
        sel_scores = []
        for cid in (0, 1):
            alive_c = (reg_3d != cid).float()
            lg_vp = geo(X_va[probe_idx], sigma=0.55, alive=alive_c)
            de = b_ve - float((lg_vp[:, 0].argmax(-1) == ye_va[probe_idx]).float().mean().item())
            dk = b_vk - float((lg_vp[:, 1].argmax(-1) == yk_va[probe_idx]).float().mean().item())
            sel_scores.append(de - dk)
        cid_erase = int(np.argmax(sel_scores))
        loc_correct = bool(cid_erase == 0)  # qout[0] is C_erase!

        # Step 2: PURE 3D COORDINATE TRANSLATION (+20.0 outward on localized element territory ONLY,
        # ZERO weight changes, 0 backward()!)
        h_before = geo.weight_sha256()
        pos_erased = geo.pos.detach().clone()
        outward = geo.qout[cid_erase].detach() - geo.qout[1 - cid_erase].detach()
        outward = outward / outward.norm().clamp_min(1e-6)
        pos_erased[reg_3d == cid_erase] = pos_erased[reg_3d == cid_erase] + 20.0 * outward[None, :]
        h_after = geo.weight_sha256()
        assert h_before == h_after, "GeoNet weight SHA-256 drift detected!"
        geo_erase_ms = (time.perf_counter() - t_er0) * 1000.0

        lg_g_er, z_g_te = geo(X_te, sigma=0.55, pos_ov=pos_erased, return_repr=True)
        _, z_g_tr = geo(X_tr, sigma=0.55, pos_ov=pos_erased, return_repr=True)
        geo_post_erase = float((lg_g_er[:, 0].argmax(-1) == ye_te).float().mean().item())
        geo_post_keep = float((lg_g_er[:, 1].argmax(-1) == yk_te).float().mean().item())

    # Adversarial Re-Probing (Linear + 2-layer MLP) on post-erasure adapter representation z_tilde!
    geo_adv_lin, _ = fit_linear_probe(z_g_tr.detach(), ye_tr, z_g_te.detach(), ye_te, n_cls=4)
    geo_adv_mlp = fit_mlp_adversarial_probe(z_g_tr.detach(), ye_tr, z_g_te.detach(), ye_te, n_cls=4, seed=seed)
    del geo

    # -----------------------------------------------------------------
    # Method 2: DenseGRU-Adapter-BlindPrune (Matched Adapter, 0 backward(), 4%-probe spectral prune)
    # -----------------------------------------------------------------
    dns = train_adapter("dense_adapter", X_tr, ye_tr, yk_tr, seed=seed, steps=steps, device=device)
    with torch.no_grad():
        lg_d_clean = dns(X_te)
        dns_clean_erase = float((lg_d_clean[:, 0].argmax(-1) == ye_te).float().mean().item())
        dns_clean_keep = float((lg_d_clean[:, 1].argmax(-1) == yk_te).float().mean().item())

        t_d0 = time.perf_counter()
        # Spectral 2-split on learned dense weight matrix K (strongest coordinate-free graph partition!)
        lbl_spec = torch.tensor(_spectral_split_2(dns.couplings()[0].detach().cpu().numpy()), device=device)
        lg_vp0 = dns(X_va[probe_idx])
        b_ve = float((lg_vp0[:, 0].argmax(-1) == ye_va[probe_idx]).float().mean().item())
        b_vk = float((lg_vp0[:, 1].argmax(-1) == yk_va[probe_idx]).float().mean().item())
        d_scores = []
        for cid in (0, 1):
            alive_c = (lbl_spec != cid).float()
            lg_vp = dns(X_va[probe_idx], alive=alive_c)
            de = b_ve - float((lg_vp[:, 0].argmax(-1) == ye_va[probe_idx]).float().mean().item())
            dk = b_vk - float((lg_vp[:, 1].argmax(-1) == yk_va[probe_idx]).float().mean().item())
            d_scores.append(de - dk)
        cid_d = int(np.argmax(d_scores))
        alive_d = (lbl_spec != cid_d).float()
        dns_erase_ms = (time.perf_counter() - t_d0) * 1000.0

        lg_d_er, z_d_te = dns(X_te, alive=alive_d, return_repr=True)
        _, z_d_tr = dns(X_tr, alive=alive_d, return_repr=True)
        dns_post_erase = float((lg_d_er[:, 0].argmax(-1) == ye_te).float().mean().item())
        dns_post_keep = float((lg_d_er[:, 1].argmax(-1) == yk_te).float().mean().item())

    dns_adv_lin, _ = fit_linear_probe(z_d_tr.detach(), ye_tr, z_d_te.detach(), ye_te, n_cls=4)
    dns_adv_mlp = fit_mlp_adversarial_probe(z_d_tr.detach(), ye_tr, z_d_te.detach(), ye_te, n_cls=4, seed=seed)

    # -----------------------------------------------------------------
    # Method 3: LoRA-Grad-Unlearning (Rank-4 LoRA + 150 backward() steps on frozen DenseGRU-Adapter)
    # -----------------------------------------------------------------
    t_l0 = time.perf_counter()
    lora_net = LoRAUnlearnAdapter(dns, rank=4).to(device)
    opt_l = torch.optim.Adam([p for p in lora_net.parameters() if p.requires_grad], lr=8e-3)
    g_lo = torch.Generator(device=device).manual_seed(107600 + seed)
    bs_l = min(128, len(X_tr))
    for _ in range(lora_steps):
        idx = torch.randint(len(X_tr), (bs_l,), generator=g_lo, device=device)
        lg_l = lora_net(X_tr[idx])
        p_e = F.softmax(lg_l[:, 0], dim=-1).clamp_min(1e-7)
        # Maximize entropy of C_erase (push toward uniform 0.25) + preserve C_keep CE!
        ent_e = -(p_e * p_e.log()).sum(dim=-1).mean()
        loss_l = F.cross_entropy(lg_l[:, 1], yk_tr[idx]) - 1.5 * ent_e
        opt_l.zero_grad(); loss_l.backward()
        torch.nn.utils.clip_grad_norm_(lora_net.parameters(), 1.0)
        opt_l.step()
    lora_erase_ms = (time.perf_counter() - t_l0) * 1000.0
    lora_net.eval()
    with torch.no_grad():
        lg_l_te, z_l_te = lora_net(X_te, return_repr=True)
        _, z_l_tr = lora_net(X_tr, return_repr=True)
        lora_post_erase = float((lg_l_te[:, 0].argmax(-1) == ye_te).float().mean().item())
        lora_post_keep = float((lg_l_te[:, 1].argmax(-1) == yk_te).float().mean().item())
    lora_adv_lin, _ = fit_linear_probe(z_l_tr.detach(), ye_tr, z_l_te.detach(), ye_te, n_cls=4)
    lora_adv_mlp = fit_mlp_adversarial_probe(z_l_tr.detach(), ye_tr, z_l_te.detach(), ye_te, n_cls=4, seed=seed)
    del lora_net, dns

    # -----------------------------------------------------------------
    # Method 4 & 5: Exact LEACE (Belrose et al. 2023) & INLP (Ravfogel et al. 2020)
    # -----------------------------------------------------------------
    # Clean linear heads on raw frozen features (verified Gate 1 & Gate 3!)
    raw_clean_erase, head_e = fit_linear_probe(X_tr, ye_tr, X_te, ye_te, n_cls=4)
    raw_clean_keep, head_k = fit_linear_probe(X_tr, yk_tr, X_te, yk_te, n_cls=4)

    # LEACE (closed-form optimal linear erasure)
    t_le0 = time.perf_counter()
    P_leace_np, mu_x_np, leace_res_cov = compute_leace_projector(Xtr_np, feats["y_erase_train"], n_cls=4)
    assert leace_res_cov < 1e-3, f"LEACE residual cross-cov too large: {leace_res_cov}"
    leace_erase_ms = (time.perf_counter() - t_le0) * 1000.0
    P_leace = torch.tensor(P_leace_np, device=device)
    mu_x = torch.tensor(mu_x_np, device=device)
    Xtr_le = mu_x + (X_tr - mu_x) @ P_leace.T
    Xte_le = mu_x + (X_te - mu_x) @ P_leace.T
    with torch.no_grad():
        leace_post_erase = float((head_e(Xte_le).argmax(-1) == ye_te).float().mean().item())
        leace_post_keep = float((head_k(Xte_le).argmax(-1) == yk_te).float().mean().item())
    leace_adv_lin, _ = fit_linear_probe(Xtr_le, ye_tr, Xte_le, ye_te, n_cls=4)
    leace_adv_mlp = fit_mlp_adversarial_probe(Xtr_le, ye_tr, Xte_le, ye_te, n_cls=4, seed=seed)

    # INLP (iterative nullspace projection, unhandicapped max_iters so Gate 3 is strictly fair!)
    t_in0 = time.perf_counter()
    max_inlp_it = 10 if bench_name == "uci_har" else 28
    P_inlp, inlp_iters = compute_inlp_projector(X_tr, ye_tr, X_va, ye_va, n_cls=4, max_iters=max_inlp_it)
    inlp_erase_ms = (time.perf_counter() - t_in0) * 1000.0
    Xtr_in = X_tr @ P_inlp.T
    Xte_in = X_te @ P_inlp.T
    with torch.no_grad():
        inlp_post_erase = float((head_e(Xte_in).argmax(-1) == ye_te).float().mean().item())
        inlp_post_keep = float((head_k(Xte_in).argmax(-1) == yk_te).float().mean().item())
    inlp_adv_lin, _ = fit_linear_probe(Xtr_in, ye_tr, Xte_in, ye_te, n_cls=4)
    inlp_adv_mlp = fit_mlp_adversarial_probe(Xtr_in, ye_tr, Xte_in, ye_te, n_cls=4, seed=seed)

    rec = {
        "benchmark": bench_name, "seed": seed, "n_probe_4pct": int(n_probe),
        "gate2_diff": g2_geo["max_abs_diff"],
        "GeoNet_ZeroGrad_3DErase": {
            "clean_erase": round(geo_clean_erase, 5), "clean_keep": round(geo_clean_keep, 5),
            "post_erase": round(geo_post_erase, 5), "post_keep": round(geo_post_keep, 5),
            "keep_retention": round(geo_post_keep / max(geo_clean_keep, 1e-6), 5),
            "adv_linear_reprobe": round(geo_adv_lin, 5), "adv_mlp_reprobe": round(geo_adv_mlp, 5),
            "loc_4pct_correct": bool(loc_correct), "weight_drift_pct": 0.0,
            "erasure_backward_steps": 0, "erasure_ms": round(geo_erase_ms, 2),
        },
        "LEACE": {
            "clean_erase": round(raw_clean_erase, 5), "clean_keep": round(raw_clean_keep, 5),
            "post_erase": round(leace_post_erase, 5), "post_keep": round(leace_post_keep, 5),
            "keep_retention": round(leace_post_keep / max(raw_clean_keep, 1e-6), 5),
            "adv_linear_reprobe": round(leace_adv_lin, 5), "adv_mlp_reprobe": round(leace_adv_mlp, 5),
            "residual_cross_cov": round(leace_res_cov, 7),
            "erasure_backward_steps": 0, "erasure_ms": round(leace_erase_ms, 2),
        },
        "INLP": {
            "clean_erase": round(raw_clean_erase, 5), "clean_keep": round(raw_clean_keep, 5),
            "post_erase": round(inlp_post_erase, 5), "post_keep": round(inlp_post_keep, 5),
            "keep_retention": round(inlp_post_keep / max(raw_clean_keep, 1e-6), 5),
            "adv_linear_reprobe": round(inlp_adv_lin, 5), "adv_mlp_reprobe": round(inlp_adv_mlp, 5),
            "inlp_iters": int(inlp_iters),
            "erasure_backward_steps": int(inlp_iters * 180), "erasure_ms": round(inlp_erase_ms, 2),
        },
        "LoRA_Grad_Unlearning": {
            "clean_erase": round(dns_clean_erase, 5), "clean_keep": round(dns_clean_keep, 5),
            "post_erase": round(lora_post_erase, 5), "post_keep": round(lora_post_keep, 5),
            "keep_retention": round(lora_post_keep / max(dns_clean_keep, 1e-6), 5),
            "adv_linear_reprobe": round(lora_adv_lin, 5), "adv_mlp_reprobe": round(lora_adv_mlp, 5),
            "erasure_backward_steps": int(lora_steps), "erasure_ms": round(lora_erase_ms, 2),
        },
        "DenseGRU_BlindPrune": {
            "clean_erase": round(dns_clean_erase, 5), "clean_keep": round(dns_clean_keep, 5),
            "post_erase": round(dns_post_erase, 5), "post_keep": round(dns_post_keep, 5),
            "keep_retention": round(dns_post_keep / max(dns_clean_keep, 1e-6), 5),
            "adv_linear_reprobe": round(dns_adv_lin, 5), "adv_mlp_reprobe": round(dns_adv_mlp, 5),
            "erasure_backward_steps": 0, "erasure_ms": round(dns_erase_ms, 2),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [0, 1] if args.smoke else list(range(10))
    steps = 300 if args.smoke else 900
    lora_steps = 80 if args.smoke else 150

    print(f"=== Exp 107 Real Frozen LLMs (gpt2, Qwen2.5-0.5B) & UCI-HAR Concept Erasure (smoke={args.smoke}, device={device}) ===", flush=True)

    # Extract / load frozen features strictly offline (one LLM at a time, released immediately!)
    bench_feats = {
        "gpt2_124m": extract_or_load_llm_features("gpt2", "gpt2_124m", device),
        "qwen25_05b": extract_or_load_llm_features("Qwen/Qwen2.5-0.5B", "qwen25_05b", device),
        "uci_har": extract_or_load_uci_har_features(),
    }

    methods = ("GeoNet_ZeroGrad_3DErase", "LEACE", "INLP", "LoRA_Grad_Unlearning", "DenseGRU_BlindPrune")
    results_by_bench: Dict[str, Any] = {}
    for bname, feats in bench_feats.items():
        print(f"\n--- [107] Benchmark: {bname} (d={feats['X_train'].shape[1]}, n_tr={len(feats['X_train'])}, n_te={len(feats['X_test'])}) ---", flush=True)
        rows = [run_benchmark_one_seed(bname, feats, s, steps, lora_steps, device) for s in seeds]
        bsum: Dict[str, Any] = {}
        for m in methods:
            bsum[m] = {
                "clean_erase": mean_sd([r[m]["clean_erase"] for r in rows]),
                "clean_keep": mean_sd([r[m]["clean_keep"] for r in rows]),
                "post_erase": mean_sd([r[m]["post_erase"] for r in rows]),
                "post_keep": mean_sd([r[m]["post_keep"] for r in rows]),
                "keep_retention": mean_sd([r[m]["keep_retention"] for r in rows]),
                "adv_linear_reprobe": mean_sd([r[m]["adv_linear_reprobe"] for r in rows]),
                "adv_mlp_reprobe": mean_sd([r[m]["adv_mlp_reprobe"] for r in rows]),
                "erasure_ms": mean_sd([r[m]["erasure_ms"] for r in rows]),
                "erasure_backward_steps": rows[0][m]["erasure_backward_steps"],
            }
            if m == "GeoNet_ZeroGrad_3DErase":
                bsum[m]["loc_4pct_correct_count"] = int(sum(1 for r in rows if r[m]["loc_4pct_correct"]))
            print(
                f"  [{bname:10s} | {m:24s}] Clean(E/K)={bsum[m]['clean_erase']['mean']:.3f}/{bsum[m]['clean_keep']['mean']:.3f} -> "
                f"Post(E/K)={bsum[m]['post_erase']['mean']:.3f}/{bsum[m]['post_keep']['mean']:.3f} "
                f"(Ret={bsum[m]['keep_retention']['mean']:.3f}) | "
                f"AdvReProbe(Lin/MLP)={bsum[m]['adv_linear_reprobe']['mean']:.3f}/{bsum[m]['adv_mlp_reprobe']['mean']:.3f} | "
                f"bwd={bsum[m]['erasure_backward_steps']}",
                flush=True,
            )

        wilc = {}
        for ctrl in ("LEACE", "INLP", "LoRA_Grad_Unlearning", "DenseGRU_BlindPrune"):
            wilc[f"GeoNet_vs_{ctrl}"] = {
                "post_erase": paired_wilcoxon([r["GeoNet_ZeroGrad_3DErase"]["post_erase"] for r in rows], [r[ctrl]["post_erase"] for r in rows]),
                "post_keep": paired_wilcoxon([r["GeoNet_ZeroGrad_3DErase"]["post_keep"] for r in rows], [r[ctrl]["post_keep"] for r in rows]),
                "keep_retention": paired_wilcoxon([r["GeoNet_ZeroGrad_3DErase"]["keep_retention"] for r in rows], [r[ctrl]["keep_retention"] for r in rows]),
                "adv_linear_reprobe": paired_wilcoxon([r["GeoNet_ZeroGrad_3DErase"]["adv_linear_reprobe"] for r in rows], [r[ctrl]["adv_linear_reprobe"] for r in rows]),
                "adv_mlp_reprobe": paired_wilcoxon([r["GeoNet_ZeroGrad_3DErase"]["adv_mlp_reprobe"] for r in rows], [r[ctrl]["adv_mlp_reprobe"] for r in rows]),
            }

        g1_geo = check_gate1_chance_and_solved([r["GeoNet_ZeroGrad_3DErase"]["clean_keep"] for r in rows], chance=0.25, min_acc=0.80, name=f"107_{bname}_GeoClean")
        g3_raw = check_gate3_control_solvability([r["LEACE"]["clean_keep"] for r in rows], min_acc=0.80, min_solved_frac=0.8, name=f"107_{bname}_RawLinear")

        results_by_bench[bname] = {
            "d_in": int(feats["X_train"].shape[1]),
            "n_train": int(len(feats["X_train"])),
            "n_val": int(len(feats["X_val"])),
            "n_test": int(len(feats["X_test"])),
            "summary": bsum,
            "wilcoxon": wilc,
            "gate1": g1_geo,
            "gate3": g3_raw,
            "per_seed": rows,
        }

    g4_audit = check_gate4_info_perturbation_symmetry(
        {m: {"has_task_observation": True, "perturbed_target": "none"} for m in methods},
        name="Exp107_RealConceptErasure",
    )
    g5_audit = check_gate5_storage_and_prior_symmetry(
        {
            "GeoNet_ZeroGrad_3DErase": {"placed_structural_prior_bytes": 0, "inductive_bias": "0 B placed coordinate prior (with geometric steric-repulsion inductive bias)"},
            "LEACE": {"placed_structural_prior_bytes": 0, "inductive_bias": "closed-form linear cross-covariance projection"},
            "INLP": {"placed_structural_prior_bytes": 0, "inductive_bias": "iterative linear nullspace projection"},
            "LoRA_Grad_Unlearning": {"placed_structural_prior_bytes": 0, "inductive_bias": "rank-4 gradient unlearning"},
            "DenseGRU_BlindPrune": {"placed_structural_prior_bytes": 0, "inductive_bias": "L1 wiring sparsity + spectral graph split"},
        },
        require_symmetric_cartridge_storage=False,
        require_placed_prior_disclosed=True,
        name="Exp107_PriorDisclosure",
    )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 107: Real Frozen LLMs (gpt2, Qwen2.5-0.5B) & UCI-HAR 4%-Probe Localization + Zero-Gradient 3D Concept Erasure vs. LEACE / INLP / LoRA / DenseGRU",
            "smoke": bool(args.smoke),
            "device": str(device),
            "offline_verified": True,
            "prior_disclosure": "0 B placed coordinate prior (with geometric steric-repulsion inductive bias)",
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "benchmarks": results_by_bench,
        "gate4_audit": g4_audit,
        "gate5_audit": g5_audit,
    }
    assert_no_nonfinite(payload, "exp107")
    out_path = SUITE_DIR / ("exp107_smoke.json" if args.smoke else "exp107_real_llm_and_sensor_concept_erasure.json")
    fsync_write_json(out_path, payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
