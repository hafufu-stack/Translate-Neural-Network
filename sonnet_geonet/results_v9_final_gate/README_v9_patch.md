# README.md Update Draft for Unified Monograph Version 9 (`Translate_Neural_Network_v9.pdf`)

> Draft prepared by `/v9-paper-carbon` (root `README.md` left untouched for author review before `git commit` / `git push`).

## Suggested Top Metadata Line Update

- **Paper (Zenodo, latest version / Concept DOI)**: https://doi.org/10.5281/zenodo.25128516  
  (`Translate_Neural_Network_v9.pdf`, **Version 9 — Parts I–XX, 91 controlled multi-seed experiments**, December 30, 2026)
- **PyPI Package (`tnn-toolkit` v0.8.1, MIT License)**: `pip install tnn-toolkit` (`sanity`, `geonet`, `ledger`, `rescue`, `shield`; two-tier `AGENTS.md` / `llms.txt` and `python -m tnn_toolkit info --json`; note that Part XX reproduction scripts reside in `sonnet_geonet/`)

## Suggested New Section: Part XX (`TNN-XX`, Experiments 87–91) Highlights

### Part XX — Developmental Causal Grafting, Symbolic Socket Bottlenecks, Unmasked Cortical Sheet Coexistence, and Hard Port-Budget Dynamic Switchboards (`Experiments 87–91`)

1. **Recipient Causal Localization & `Top-8` Sparsity (`Exp 87`, `n=10`)**:
   - Symmetric `0%`-overlap donor × recipient state interventions prove causal execution is strictly localized to recipient modules (`D_corr -> R_disjoint` joint `IIA = 0.000 ± 0.000`, target output switch `0.000`, `p = 0.0020`), while representations diffuse across message-passing steps (`t = 0..5`).
   - Zero-tuning fixed-`sigma=0.6` + `Top-8` neighbor truncation reduces active communication MACs by **83.0%** (`2,256 -> 384` edges) without degrading `GeoNet` modularity (`func_cka_auto IIA = 0.889 ± 0.137`, `p = 0.5566`).
2. **Unidirectional Developmental Growth Law & `SE(3)` Port Alignment (`Exp 88`, `n=10`)**:
   - Enforcing task-agnostic biological Rules 1–3 (`K[old, new] = 0`, `Kout[old, new] = 0`, homeostatic `Kin_old` gain normalization, associative `Kin[C] = 0`) with `SE(3)` output-port facing alignment enables **39-parameter** `GeoNet-Dev-SE3-Assoc` (`+4,225p` internal C compute) to reach **`0.998 ± 0.006`** specialist retention, **`1.000 ± 0.000`** new-task accuracy, and **`0.985 ± 0.046`** causal Grafting `IIA`—matching **612-parameter** manual-surgery Progressive Neural Networks (`IIA = 1.000`, `p = 0.5000`) while outperforming translation-only placement (`IIA = 0.206`, `p = 0.0020`) and 41-parameter inner-product `LowRank` (retention `0.772`, `IIA = 0.315`, `p <= 0.0039`).
3. **Symbolic Relay Socket Bottleneck (`Exp 89`, `125 -> 500 OOD`, `n=10`)**:
   - Compressing specialist outputs into symbolic 5D probability pins (`Socket-5D`, `+100p` shared `5 -> 20` linear projection) raises Few-Shot compositional OOD accuracy on `GeoNet` (`39p` coupling) from `0.424 ± 0.085` (`Full-36`) and `0.583 ± 0.100` (`Socket-20D`) to **`0.950 ± 0.050`** (`IIA = 0.962 ± 0.037`, `p = 0.0020`; architecture-general across `LowRank` `0.935` and `DenseSurgery` `0.954`).
4. **Online Stochastic Distractors: Unmasked Sheet Coexistence & `O(1)` 2D Cortical Grid Selectivity (`Exp 90`, `n=10`)**:
   - Under per-step resampled online stochastic distractors (`5` fresh evaluation draws), unmasked **39-parameter** `GeoNet-Sheet` (`R = 3.5, sigma_old = 0.6, sigma_c = 1.0`, **zero manual block-diagonal masks**) preserves **`0.996 ± 0.008`** simultaneous All-6 specialist coexistence, **`1.000`** accuracy, and **`0.988 ± 0.036`** causal `IIA` (matching **1,548-parameter** manual-mask `Dense-OracleSurgery`, whereas unmasked 41-parameter `LowRank-Sheet` collapses to `0.341` coexistence and `0.025` `IIA`, `p = 0.0020`).
   - On `3x3` (`M=9`) and `4x4` (`M=16`) 2D cortical socket grids (`z = 1.0`), `O(1)` **39-parameter** `GeoNet` significantly outperforms `O(M)` **252p / 336p** `DenseSurgery` PNNs on Few-Shot-125 (`M=9`: **`0.992 ± 0.009`** vs. `0.968 ± 0.025`, `p = 0.0039`; `M=16`: **`0.989 ± 0.011`** vs. `0.972 ± 0.027`, `p = 0.0195`, `10/10 >= 0.95`), while transparently scoping `FewShot64` parity (`p >= 0.4316`) and `M16_Full625` critical-window pruning bimodality.
5. **Unit-Ball Confined Hard Port-Budget Dynamic Switchboard (`Exp 91`, `10,000` steps)**:
   - Under a strict 1-port-per-element deterministic hard-plug budget (`V_MAX = 0.45`, provable static oracle ceiling `0.60` when `N = M`), unit-ball confinement (`||p_t||_2 <= 1.0`) + degree-normalized messaging (`SwitchConfined`) prevents Gumbel radial escape (`||p_T||_2: 3.649 -> 1.000`), accelerates early/mid-step (`t = 0..4`) port coverage (`0.600 -> 0.751`), and breaks the `0.60` static ceiling at `M=4, N=4` (**`0.801 ± 0.096`**, `9/10 > 0.60`, `p = 0.0039` vs. `0.601` static), while restoring the `M=8, N=16` static positive control (`0.361 -> 1.000 ± 0.000`, `5/5`) and bounding `M=8, N=8` exploration variance.
