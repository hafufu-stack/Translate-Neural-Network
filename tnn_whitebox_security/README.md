# Geometry, Entropy, or Architecture? — White-Box Adaptive Audit of Spatial-Phase Defenses for Open-Weight LLMs and Tool-Calling Agents

[![DOI (White-Box Security)](https://zenodo.org/badge/DOI/10.5281/zenodo.25905993.svg)](https://doi.org/10.5281/zenodo.25905993)

- **Zenodo Preprint (Concept DOI — always resolves to the latest version):** [https://doi.org/10.5281/zenodo.25905993](https://doi.org/10.5281/zenodo.25905993)
- **Companion Unified Monograph (Concept DOI):** [https://doi.org/10.5281/zenodo.25128516](https://doi.org/10.5281/zenodo.25128516)
- **Author:** Hiroto Funasaki (`hifunsk@gmail.com` | ORCID: [0009-0004-2517-0177](https://orcid.org/0009-0004-2517-0177))

This directory contains the complete reproducible PyTorch / HuggingFace verification suite, `os.fsync()`-flushed 5-seed JSON logs (`seeds = [2027, 2028, 2029, 2030, 2031]`), diagnostic reports, and 300-DPI publication figures for the standalone white-box security paper.

---

## Core Principle: Falsification-First Five-Gate Adaptive Protocol

Every spatial-phase defense hypothesis is tested offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) across **`GPT-2` (124M, `WikiText-2`)**, **`Qwen/Qwen2.5-0.5B-Instruct`**, and **`microsoft/Phi-3-mini-4k-instruct` (3.8B)** against:
1. **Equal-byte non-geometric & 1D controls** trained with 100% symmetric domain-crosstalk or contrastive-margin losses (`CryptoSignMask`, `Block-CryptoSignMask`, `1D-Channel-Mask`, `Never-Trained-Scratch`, `HighD-Step1-Anchor`, `1D-CUSUM`, `Bottlenecked-Bilinear (+Contrastive-Margin)`, `Bottlenecked-3D-RBF (w=0)`).
2. **Standard cryptographic & system-security baselines** (`AES-256`, `Code-Offset ECC Fuzzy Extractor + AES-256`, `SHA-256 CTR`, `CaMeL` least-privilege tool masks).
3. **White-box adaptive adversaries** (Kerckhoffs $\mathrm{SO}(3)$ norm-correlation permutation recovery + $128\times 6\text{D}$ local MLPs, multi-start Adam / frequency homotopy / CMA-style ES key inversion, 7-configuration unclamped BPDA-PGD, 152K-vocabulary discrete GCG, unseen 24-step benign session extrapolation, and $L=16$ thin-film semantic drift).

---

## Summary of 5-Seed Findings (`seeds = [2027..2031]`)

1. **Audit I — Weight Locking & Continuous Phase Sensitivity (`results_tnn_security_v2.json`, `v3.json`, `v4.json`)**:
   - Inter-layer $\mathrm{SE}(3)$ sandwich locks leak **`100.0 ± 0.0%` of 256-chunk permutations at $N_{\mathrm{cal}}=16$** via $\mathrm{SO}(3)$ norm preservation.
   - Internal $2{,}048\text{ B}$ phase keys neutralize leaked weights ($\mathrm{DSR}_{\mathrm{FT}} = 1.03\times$), but non-geometric `CryptoSignMask` matches neutralization ($0.98\times$) with lower Adam inversion (`27.5%` vs. `35.2%`, $p_t = 2.9\times 10^{-4}$).
   - Under physical key drift $\sigma \in [0, 0.25]$, **`ECC-Fuzzy-Extractor + AES-256` (`240 B` helper)** achieves `99.0%` decoding up to $\sigma=0.03$ and chance-level **`6.7%`** white-box inversion vs. **`24.8%`** for continuous `TNN-Phase-Lock (w=12)` ($p_t = 8.8\times 10^{-5}$).
2. **Audit II — Unlearning, Selective Key Revocation & ID-Free Continuous Excision (`results_tnn_security_v2.json`, `v4.json`)**:
   - `Never-Trained-Scratch` proves `92%` of apparent $K=100$ LoRA revival on `Seen20` is ordinary few-shot learning; on `Unseen32`, 3D excision (`2.6%` AUC) and 1D routing (`6.2%`) match `Scratch` (`4.2%`).
   - Matching crosstalk penalties proves `Block-CryptoSignMask` and `1D-Channel-Mask` match `TNN-3D-MultiKey` in $0\text{ B}$ weight-edit revocation on `GPT-2` and `Qwen2.5-0.5B` ($p_t \ge 0.242$).
   - Genuine 3D superiority survives strictly in **topic-ID-free continuous radial excision** across $M=16$ hierarchical leaves (**`3D-Star-IDFree` AUPC `0.5724`** vs. `0.4849` `1D-Channel-IDFree`, $p_t=0.0024$, and `0.2781` `1D-Line-IDFree`, $p_t=7.9\times 10^{-4}$).
3. **Audit III — Obfuscated Gradients & Real Autoregressive JSON Agent Slow-Drift (`results_tnn_security_v4.json`)**:
   - Discrete GCG exposes **`+98.0 pp` gradient masking** on `Multi-1D` ensembles (`0.0%` PGD/BPDA vs. `98.0%` GCG); every external detector reaches `90.3%`–`100.0%` worst-case ASR.
   - Across `1,080` real JSON trajectories on `Qwen2.5-0.5B-Instruct` and `Phi-3-mini-4k-instruct`, 6-factor ablation yields **`NON_3D_DOMINATES`** (`Phi-3` `HighD-Step1-Anchor` TPR@5% `99.1%` vs. `Pure-3D` `0.2%`), before collapsing to **`2.4%`–`4.8%`** on unseen 24-step benign sessions (`72.3%`–`81.3%` FPR) and `L=16` thin-film drift.
4. **Audit IV — Symmetric Fail-Closed Intent-Phase Circuits & $\mathrm{SO}(2)$ Phase-Gauge Keys (`results_tnn_security_v4.json`, `results_tnn_security_v4_c1_patch.json`)**:
   - Under 100% symmetric contrastive-margin training on `Qwen2.5-0.5B-Instruct` ($K=16, d_{\mathrm{sub}}=8$, zero residual bypass, `100.0%` Gate-3 authorized canary accuracy across all 4 conditions): `Bottlenecked-Bilinear (+Contrastive-Margin)` fails (`100.0%` BPDA-PGD, `40.0%` GCG); `Bottlenecked-3D-RBF (w=0)` blocks 4-token discrete GCG (`0.0%`) via compact radial confinement while failing continuous BPDA-PGD (`100.0%`); and **`TNN-Intent-Phase` ($\omega_k \in [4,12]$)** drives **both 7-config BPDA-PGD and 152K discrete GCG to `0.0 ± 0.0%`** ($5/5$ seeds, $p_t < 10^{-6}$, `98.9%` benign utility).
   - In split inference, 2D-paired `SO(2)` `Phase-Gauge` cuts invariant eavesdropping `100.0% -> 15.1%` (trailing `SHA-256 CTR` `7.0%`) while retaining **`99.9 ± 0.3%` accuracy at $\Delta t=0.03$ clock jitter** (vs. `SHA-256 CTR` `6.3 ± 0.6%`).

---

## Reproduction Commands (from Repository Root)

```bash
# Definitive v4 5-seed suite (Suite A + Suite B + Suite C) & symmetric C1 ablation patch
python tnn_whitebox_security/run_all_security_v4.py
python tnn_whitebox_security/patch_c1_symmetric_contrastive.py

# Regenerate publication English Figures 1–4 (saved to tnn_whitebox_security/figures_paper_v1/)
python tnn_whitebox_security/generate_paper_v1_figures.py

# Earlier progression suites (v1 -> v2 -> v3)
python tnn_whitebox_security/run_all_security_pillars.py
python tnn_whitebox_security/run_all_security_v2.py
python tnn_whitebox_security/run_all_security_v3.py
```

## Citation

```bibtex
@misc{funasaki2027whitebox_security,
  author       = {Funasaki, Hiroto},
  title        = {Geometry, Entropy, or Architecture? A White-Box Adaptive Audit of Spatial-Phase Defenses for Open-Weight LLMs and Tool-Calling Agents},
  year         = {2027},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25905993},
  url          = {https://doi.org/10.5281/zenodo.25905993}
}
```
