# RoLA-Net Paper — Complete Writing Plan & Project Context

**Purpose of this document:** a full handoff so any AI assistant (or the author) can continue this paper from any point without re-deriving context. Read this fully before writing or suggesting new experiments.

---

## 1. Who this is for, and why

The author is an undergraduate (2nd year, RUET, Electronics & Telecommunication Engineering) writing their first research paper. **The paper's purpose is to support a fully-funded graduate scholarship application in the USA** — not a research career. This shapes priorities:

- A modest, honest, fully-defensible result beats an ambitious, overclaimed one.
- The author must be able to explain every part of the work in an interview/SOP — do not let complexity outpace their understanding.
- Do not suggest additional experiments "for completeness" unless they meaningfully strengthen the paper — the experimental phase is functionally **done** (see Section 4).
- The author's Python is intermediate-and-growing (started this project with zero Python); code has increasingly been written directly by Claude/AI tools rather than the author, but the author reviews and questions everything — do not assume they cannot follow technical explanations.

## 2. The paper's core claim (do not drift from this)

> Lightweight AMC architectures (LWAMCNet, CSPMNet, ULCNN, and our own RoLA-Net) all generalize almost perfectly across independently-generated datasets of the same channel-modeling family (RadioML2016.10A → 2016.10B, <0.4pp accuracy loss), but all degrade severely (20-27pp) under channel impairments not represented in training (Rician/Rayleigh fading, CFO). Dataset-to-dataset variation is not the bottleneck for this literature; unmodeled channel physics is.

Everything in the paper should serve this claim. RoLA-Net itself (the efficient architecture) is necessary scaffolding to make the claim credible on a real, competitive model — not the paper's main point on its own.

## 3. RoLA-Net: the proposed model

**Identity:** complex subband front-end (CSPMNet-inspired) + ComplexBatchNorm (ULCNN-inspired, applied to zr/zi jointly at the front-end) + depthwise-separable residual backend with GDWConv (LWAMCNet-inspired).

**Final checkpoint:** `hybrid_cbn_final.pt`, defined by `hybrid_model_cbn.py`. Config: `num_subbands=8, stem_channels=32`. **23,971 parameters.**

**Architecture blueprint** (verified via forward hooks, see `table2_architecture_blueprint.md`):
Complex subband front-end (280 params, incl. 40 for ComplexBN) → stem 1×1 conv (3,872) → 3× DSC residual stack (6,304 each) → GDWConv (544) → FC+softmax (363).

**Do not confuse RoLA-Net with these similar-but-different checkpoints:**

- `backend_cut_final.pt` — same width (8 subbands/32 stem) but **plain BatchNorm**, not ComplexBN. 61.42% clean vs RoLA-Net's 61.33%. Used as RoLA-Net's direct ablation counterpart to isolate ComplexBN's effect.
- `ablation_narrowband_aug_and_bn.pt` — different width (8 subbands/**64** stem), 29,067 params, 62.31% clean. This is NOT RoLA-Net. An earlier paper draft mistakenly used this checkpoint's numbers (62.37%/94.0%) in the literature comparison table — **corrected** in `table5_literature_comparison.md`. Do not reintroduce this error.

## 4. Experimental status: DONE. Do not add more experiments without a strong reason.

All final data is verified and saved as 9 markdown files + index in `/mnt/user-data/outputs/`:

- `00_INDEX.md` — start here
- `table1_dataset_characteristics.md` — RadioML2016.10A/10B specs
- `table2_architecture_blueprint.md` — RoLA-Net layer-by-layer
- `table3_width_ablation.md` — subband/stem width study (backend-cut vs frontend-cut: statistically inconclusive, single seed, ~0.3pp apart — do not claim one is superior)
- `table4_latency_benchmark.md` — CPU/GPU latency, all 4 models. Notable: CSPMNet has highest CPU latency but LOWEST GPU latency (params don't predict GPU latency at batch=1)
- `table5_literature_comparison.md` — vs CNN2/CLDNN/IC-AMCNet/LSTM2/LWAMCNet. **Contains an open caveat: MaxAcc (91.76%) is from only 7 sampled SNR points, not a full 20-point sweep on the exact final checkpoint — flag this to the author before final submission, don't silently "fix" it by guessing.**
- `table6_augmentation_bn_ablation.md` — plain/aug_only/bn_only/aug_and_bn at fixed 8-subband/64-stem width
- `table7_domain_shift_robustness.md` — **headline table.** CSPMNet/ULCNN/RoLA-Net under clean/Rician K=10,3,1/Rayleigh K=0/CFO
- `table8_snr_crossover.md` — 7-point SNR sweep, all 4 models
- `table9_cross_dataset_generalization.md` — 2016.10A→2016.10B zero-shot, restricted/unrestricted/gap

**Protocol used for ALL final numbers:** RadioML2016.10A, 85/15 train/val split (`random_state=42`, stratified), 4× I/Q rotation augmentation (90°/180°/270°, justified because rotation doesn't change modulation identity), narrow-band (−12 to −6 dB) validation-loss checkpoint selection, **patience=20** early stopping. This patience value was made consistent across RoLA-Net, ULCNN, and CSPMNet after an earlier inconsistency (patience=35 for baselines) was caught and fixed — the current checkpoints (`ulcnn_pat20_clean_snr.pt`, `cspmnet_pat20_clean_snr.pt`, `hybrid_cbn_final.pt`) are all protocol-matched. Do not mix in numbers from any older, pre-fix checkpoint.

**Known, deliberately-not-fixed findings (report honestly, don't paper over):**

- AM-SSB "attractor" effect: at low SNR, models default to predicting AM-SSB (their learned "noisy/uncertain" class) — since 2016.10B lacks this class, this costs 3-4pp of "unrestricted" accuracy across all 3 models. Real finding, minor, one sentence in Discussion.
- ULCNN has the best Rayleigh-fading robustness of the three models but the worst CFO robustness — no model dominates every shift type. This asymmetry was originally overstated due to the patience mismatch (now corrected: CFO drop was −22.71pp, is now −17.89pp) but remains real and directionally the same.
- RoLA-Net trails its own plain-BN counterpart (`backend_cut_full`) at exactly −12dB on clean data (12.75% vs 15.69%) despite winning on fading robustness overall — a genuine local exception worth one honest sentence, not hidden.

## 5. Paper structure & current writing status

**File:** `/mnt/user-data/outputs/paper_draft.md` (single living document, grows section by section)

- **Title/Abstract:** placeholder, write last
- **Section I (Introduction):** ✅ DRAFTED. Motivates AMC, reviews LWAMCNet/CSPMNet/ULCNN, states the gap, states contributions, gives paper organization. Has `[cite]` placeholders needing real BibTeX (see Section 7 below).
- **Section II (Related Work):** not started. Should expand briefly on LWAMCNet/CSPMNet/ULCNN (already summarized in Intro) plus general AMC background (likelihood/feature-based methods, DL-era shift) — draw from the literature review done early in this project (surveys read: Zheng et al. 2025, Thakur & Imtiaz 2026 MDPI review).
- **Section III (RoLA-Net Architecture):** not started. Use Section 3 above + `table2_architecture_blueprint.md`. Explain: why complex subband front-end (physics-motivated, preserves I/Q coupling), why ComplexBN (joint covariance whitening vs independent-channel normalization — explain the motivation via the fading-robustness ablation result), why DSC+GDWConv backend (parameter efficiency, cite the "most params are in generic channel-mixing convs, not the front-end" observation the author made themselves).
- **Section IV (Experimental Setup):** not started. Datasets (Table 1), training protocol (see Section 4 above), evaluation protocol (narrow-band checkpoint selection — explain WHY: near-chance bins add noise to selection signal), hardware (RTX 5060).
- **Section V (Ablation Study):** not started. Tables 3, 4, 6. Report the width-lever finding honestly (inconclusive between backend/frontend cut) — this is a case where an earlier fast "screening" result was WRONG and got overturned by a full-rigor rerun; worth a sentence on why (screening protocols can mislead, always confirm with matched full-rigor runs before reporting).
- **Section VI (Domain-Shift Results):** not started. This is the paper's core section. Table 7 (controlled impairments) then Table 9 (cross-dataset) then Table 8 (SNR crossover) as supporting detail. Lead with the fading-vs-CFO asymmetry and the ComplexBN-helps-fading-not-CFO finding (real, evidence-backed: compare RoLA-Net vs `backend_cut_full`/plain-BN ablation variants on fading specifically).
- **Section VII (Discussion):** not started. Central point: dataset shift (Table 9) vs channel-physics shift (Table 7) contrast. Also: no model dominates every shift type (ULCNN fading-vs-CFO asymmetry); bigger isn't safer (CSPMNet, 10x RoLA-Net's params, doesn't dominate robustness).
- **Section VIII (Limitations):** not started. Must include: (a) single-seed ablations — small differences (<1pp) are indicative not definitive; (b) domain-shift tests are synthetic-to-synthetic (2016.10A→10B) or purely synthetic perturbation, not real hardware-captured signals; (c) Table 5's MaxAcc caveat (Section 4 above); (d) width-lever inconclusiveness (Section 4 above).
- **Conclusion:** not started, straightforward once above is done.
- **Abstract:** write last, ~150-200 words, should mention: RoLA-Net (23,971 params), competitive clean accuracy, the domain-shift finding as the headline result.

## 6. Open task: LWAMCNet reproduction (author's ask, still pending)

The author wants to run LWAMCNet on the same protocol for a per-SNR curve comparison. **No official LWAMCNet public code was found** (search returned MCLDNN/ULCNN/MCNet repos, not LWAMCNet). **Path forward:** `hybrid_model.py` already contains a faithful implementation of LWAMCNet's actual contributions (DSC residual stack + GDWConv reconstruction, per the original paper's Fig. 2 and Sec. 3.2) — build a standalone `lwamcnet_faithful.py` using ONLY those components on a plain conv stem (no complex subband front-end, since that's CSPMNet's contribution, not LWAMCNet's), matching the original paper's Table 2 layer spec (6 DSC stacks, kernel 1×5, for RadioML2016.10A specifically use L=3 per the paper's own tuning). Train under the same patience=20 protocol as everything else. This is buildable from existing code, not a dead end — pick this up as the next concrete task if the author returns to it.

## 7. Outstanding small tasks

- Real BibTeX for LWAMCNet (Wang et al. 2021, Electronics journal), CSPMNet (Zhang et al. 2026, arXiv 2605.25099), ULCNN (Guo et al. 2024, IEEE IoT Journal)
- Confirm whether this is one unified paper (current assumption) or the earlier-considered two-paper split — was tentatively unified but never explicitly re-confirmed by the author after Section I was drafted
- Resolve Table 5's MaxAcc caveat (Section 4) before final submission
- Model name "RoLA-Net" = Robust Lightweight AMC Network, chosen by the author from options Claude suggested

## 8. Environment/style notes

- Author compiles LaTeX with MiKTeX — tables are being written in LaTeX (`booktabs`, `pifont` for checkmarks) separately from this markdown planning doc
- Tone throughout this project: direct, no cushioning, catch mistakes proactively, never let fabricated/estimated numbers pass as real data
