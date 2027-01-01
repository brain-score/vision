"""LAION-fMRI benchmark registration.

Benchmark registry: 20 headline variants matching the authors' re:vision framework.

Headline ridge encoding variants — predict per-voxel responses from model features
using kernel/dual ridge with per-fit CV alpha selection over a 21-value log-spaced
sweep (1e-10 to 1e10).
  - Per-subject pool (5,833 stim/subject, drives the leaderboard rank):
      Zerbe2026_fmri_persubject.{V1,V2,V4,IT}-{tau,ood}-ridgecv  (8 variants)
  - Shared pool (1,492 stim, cross-subject comparison):
      Zerbe2026_fmri.{V1,V2,V4,IT}-{tau,ood}-ridgecv             (8 variants)

Headline RSA variants — representational alignment via RDM Spearman:
  - Shared pool only (Nili ceiling requires shared stim across subjects):
      Zerbe2026_fmri.{V1,V2,V4,IT}-rdm-pearson                   (4 variants)

Total registered: 20.

Available via the public API but intentionally not registered to keep the
leaderboard focused:
  - Fixed alpha=1 ridge: LAIONfMRI(region, split, metric_type='ridge')
  - `cluster_k5` splits (re:vision Method 2; tracks `ood` ~1:1 in IT, 5x compute):
      LAIONfMRIClusterCV('V1') and friends
  - 9 per-OOD-category breakdowns:
      LAIONfMRI('IT', 'ood_shape'), LAIONfMRI('IT', 'ood_gabor'), ...
  - IT_full ablation (V4 ∪ IT union):
      LAIONfMRI('IT_full', 'tau'), LAIONfMRIRSA('IT_full'), ...
  - V3 — not in Brain-Score's canonical region set; skipped here

NOTE: Brain-Score's plugin discovery does a literal text-grep for lines that
assign a quoted identifier in `benchmark_registry`, so each variant must be
listed explicitly here.
"""

from brainscore_vision import benchmark_registry

from .benchmark import LAIONfMRI, LAIONfMRICKA, LAIONfMRIRSA

# ── Per-subject pool ridgecv variants (HEADLINE) ──────────────────────────
# Each subject's 5,833-image pool (1,121 shared + 4,712 subject-unique).
# Exposes generalization to subject-specific stimulus distributions —
# where weak models collapse and only strong models hold their score.
benchmark_registry["Zerbe2026_fmri_persubject.V1-tau-ridgecv"] = lambda: LAIONfMRI(
    "V1", "tau", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.V1-ood-ridgecv"] = lambda: LAIONfMRI(
    "V1", "ood", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.V2-tau-ridgecv"] = lambda: LAIONfMRI(
    "V2", "tau", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.V2-ood-ridgecv"] = lambda: LAIONfMRI(
    "V2", "ood", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.V4-tau-ridgecv"] = lambda: LAIONfMRI(
    "V4", "tau", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.V4-ood-ridgecv"] = lambda: LAIONfMRI(
    "V4", "ood", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.IT-tau-ridgecv"] = lambda: LAIONfMRI(
    "IT", "tau", dataset_prefix="Zerbe2026_fmri_persubject"
)
benchmark_registry["Zerbe2026_fmri_persubject.IT-ood-ridgecv"] = lambda: LAIONfMRI(
    "IT", "ood", dataset_prefix="Zerbe2026_fmri_persubject"
)

# ── Shared pool ridgecv variants (cross-subject comparison) ───────────────
# Same 1,492 images across every subject — comparable to Allen2022 / Hebart2023.
benchmark_registry["Zerbe2026_fmri.V1-tau-ridgecv"] = lambda: LAIONfMRI("V1", "tau")
benchmark_registry["Zerbe2026_fmri.V1-ood-ridgecv"] = lambda: LAIONfMRI("V1", "ood")
benchmark_registry["Zerbe2026_fmri.V2-tau-ridgecv"] = lambda: LAIONfMRI("V2", "tau")
benchmark_registry["Zerbe2026_fmri.V2-ood-ridgecv"] = lambda: LAIONfMRI("V2", "ood")
benchmark_registry["Zerbe2026_fmri.V4-tau-ridgecv"] = lambda: LAIONfMRI("V4", "tau")
benchmark_registry["Zerbe2026_fmri.V4-ood-ridgecv"] = lambda: LAIONfMRI("V4", "ood")
benchmark_registry["Zerbe2026_fmri.IT-tau-ridgecv"] = lambda: LAIONfMRI("IT", "tau")
benchmark_registry["Zerbe2026_fmri.IT-ood-ridgecv"] = lambda: LAIONfMRI("IT", "ood")

# ── Shared pool RSA variants (representational alignment) ─────────────────
# Per-subject RDM × model-RDM Spearman r, averaged across 5 subjects.
# Only registered for the shared pool — Nili ceiling needs shared stimuli.
benchmark_registry["Zerbe2026_fmri.V1-rdm-pearson"] = lambda: LAIONfMRIRSA("V1")
benchmark_registry["Zerbe2026_fmri.V2-rdm-pearson"] = lambda: LAIONfMRIRSA("V2")
benchmark_registry["Zerbe2026_fmri.V4-rdm-pearson"] = lambda: LAIONfMRIRSA("V4")
benchmark_registry["Zerbe2026_fmri.IT-rdm-pearson"] = lambda: LAIONfMRIRSA("IT")

# Linear CKA -- rides the same activation cache entry as the ridge/RSA variants
# above, so these cost no additional forward pass once any Zerbe variant has run.
benchmark_registry["Zerbe2026_fmri.V1-cka"] = lambda: LAIONfMRICKA("V1")
benchmark_registry["Zerbe2026_fmri.V2-cka"] = lambda: LAIONfMRICKA("V2")
benchmark_registry["Zerbe2026_fmri.V4-cka"] = lambda: LAIONfMRICKA("V4")
benchmark_registry["Zerbe2026_fmri.IT-cka"] = lambda: LAIONfMRICKA("IT")
