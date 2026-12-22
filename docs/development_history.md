# Development history

Version 0.1.0 has not been published yet. The package was built in nine merged pull requests between 2026-12-18 and
2026-12-21 (merge commits of `develop`, `git log --merges`); the entries below are newest first, from `CHANGELOG.md`, the
pull requests and the unit reports of the coordination records. Each entry says what changed and why, and points to the page
that holds the method.

## Unreleased (toward 0.1.0)

### #9 Decoder platforms of the certified recovery (merge 0cdd97e, 2026-12-21; feature commit 945e6c4)

`CertifiedCodec.decode(..., backend="torch", device="cpu"|"cuda")` computes the projection in float64 with
`teselado.learned.project.project_torch`, beside the numpy reference. Why: the certified bound has to hold on the decoder
platforms the product measures (the CPU reference, the CUDA decoder, the browser), and a CUDA decoder is the place a
platform difference appears. The K = 1 exact solve and the K = 3 semismooth Newton were ported with the same constants (50
iterations, tolerance $10^{-12}$, Armijo $10^{-4}$); the per-region sums use `torch.segment_reduce` over a stable label
order, so the CUDA path has no atomics and is deterministic. The core stays torch-free.

Measured (engine-platforms-2026-12-18): torch on CPU matches numpy to $10^{-12}$ of the range on every test field; CUDA
matches within the decoder tolerance `delta`; the bound and the integrals hold on both. Two notes recorded by the unit: for
K = 3 a region whose target is out of reach has a multiplier that diverges (about $10^{11}$) and two correct implementations
then differ by $5\times10^{-7}$ in $v$ at values where $\phi^T\lambda$ crosses zero, so only the bound is a contract there and the
codec makes such regions exact by refinement; and a zarr/numcodecs plugin of the product's environment breaks pytest at
start-up unless `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is set. See [architecture.md](architecture.md) (decoder platforms).

### #8 Training record and per-field domains (merge fe073c6, 2026-12-18; commits 8b0440c, 673f512, 332299e)

The record of `fit` gains `curve`, `train_seconds`, `eval_seconds` and, for `set-field` and `tessellation`, `val_rel_l2_mean`
(the patch-mean reference). `fit` takes one domain per field (`domain` as a sequence, `val_domains`), with per-domain
structures in a 64-entry least-recently-used cache. Why: the product's train stage must report whether a network beats the
patch means, and the mesh case has a different mesh in every field. A guard keeps pinned hashes platform specific
(finding F22: the develop CI failed on `test_set_field_bytes_unchanged` after #7 because torch rounds differently across
platforms). The pins depend on the torch thread count; they were recorded with 2 threads. See [training.md](training.md).

### #7 Bound-targeted tessellation and the `tesela` codec (merge 3e4c4c6, 2026-12-18; commits d5509db, 1f27eed, 5f70373, cfdde4b, f1b6815, ef511b7)

Quad and k-d candidate trees pruned bottom-up on coded bits,

$$J^*(n) = \chi(n) + \min\big(\min_l J_{\rm leaf}(n,l),\ \textstyle\sum_{c} J^*(c)\big),$$

a residual set-field network with patch-scale conditioning, per-patch per-prefix certified bounds on a logarithmic grid, the
`tesela` certified codec on top of it, `Description.truncate`, a default `Codec.decode_prefix` and `residual_codes`. Why:
a fixed patch size spends the same symbols everywhere, and a truncated description should carry its own error bars. Measured
(engine-tessellation-2026-12-18): the estimate of the coded bits is 0.998 of the actual on a 128 x 384 field; certified over
measured bound has median 1.081 and maximum 1.085; the encode of `tesela` takes 25.6 s there, above the 20 s target. The
trained network barely beat the patch mean on the unit's synthetic field after 300 CPU steps (finding F21); on real fields
with GPU training it did (F23). See [tessellation_theory.md](tessellation_theory.md).

### #6 Mean-anchored base (merge 8b8cb47, 2026-12-18; commits 6a61402, d5c6c33, 673db63)

The `anchor` parameter of `certified` (`none`, `means`, `auto`, default `auto`): the description first carries the region
means at step $2b$ and the base codes the field minus that anchor. Why: on the first real case (a field that is mostly a
near-constant background) the certified recovery cost 2.59, 1.37 and 1.20 times Lorenzo's rate at three bounds, because
Lorenzo's frozen errors on the background put every block integral off by about 49 tolerances (finding F20). With the anchor
the engine measures 1.419, 1.189 and 1.080 against 2.438, 1.477 and 1.338 on six fields. A spec test that asked for a ratio of
0.6 on a synthetic field measured 0.688 and was kept as a strict expected failure, then replaced by a test at the measured
threshold (673db63). See [certified_recovery_theory.md](certified_recovery_theory.md) section 5.

### #5 Learned tokenizers (merge 9fdcfe8, 2026-12-18; commits 86be199, 0c8ddea, e648a67)

`vqvae`, `fsq`, `rfsq` (residual FSQ with `decode_prefix` and measured prefix bounds), `ae-predictor` (autoencoder or
block-local Lorenzo prediction per 32 x 32 block) and `set-field`, each with an error-bounded residual, a hashed trainable
state, `fit` with checkpoints and a deterministic CPU decode path; the `learned` extra (`torch>=2.4`,
`vector-quantize-pytorch>=1.34`, `einops>=0.8`). Why: the product compares discrete learned representations with the
established compressors under the same bound. Design decisions recorded by the unit: the Lorenzo of `ae-predictor` is
block-local so blocks are independent; a layer norm sits before the FSQ head of `set-field` (without it the symbols
collapsed to one value); GroupNorm groups are `max(1, min(8, c // 8))`; `fit` clamps the warm-up to half the steps. See
[codecs.md](codecs.md).

### #4 Python 3.11 floor (merge ec7e3cb, 2026-12-18; commits cae9791, 08c501b, 301596d)

The engine requires Python 3.11 or newer and its CI tests 3.11 and 3.13. Why: the `zfpy` binding of the `codecs` extra
publishes wheels for CPython 3.11 to 3.15 only, its source build failed on the 3.10 runner (develop CI run 50317030567), and
Python 3.10 reached its end of life in October 2026 (finding F19).

### #3 Established codecs (merge e09791d, 2026-12-18; commits 25cf1f0, 02f173e, e99c438)

`zstd` (lossless reference), `sz3`, `zfp` and `sperr` wrapped in the container with verify-and-escape; the patch codecs
`patch-pca`, `shape-gain-vq` (trainable, with a hashed shared state) and `legendre`, each holding the bound through an
error-bounded residual; `NotApplicableError`; the libraries as the extra `codecs`. A second round replaced the per-patch
entropy estimate of the Legendre degree choice by a field-level two-pass choice with leave-one-out and a guard against the
best uniform degree, because the first estimator picked degrees that did not pay off in the shared model (a first-round 1D
field cost 8.78 bits per value against 3.96 for Lorenzo; after the second round 7.38). The SPERR filter fails and can crash on
1D arrays and on axes of size 1, so those are `NotApplicable`. See [codecs.md](codecs.md).

### #2 Certified conservative recovery (merge 1ffc8fa, 2026-12-18; commits 30c32d0, 154464c, 09ba536, a80e6df)

The `certified` codec (box-constrained projection onto the quantized region integrals, local refinement, in-process
verification), `project`, `feasible`, `regions_for`, `recovery_inputs`, and the `lsq-projection` and `tightened-bound`
baselines. The first design refined whole regions and measured a rate of 1.1484 times plain Lorenzo on a 256 x 256 power-law
field, above the 1.10 gate; the coordinator decided on value-level marked refinement and a box share `beta="auto"`,
which measures 1.0468 (commit a80e6df). The default decoder tolerance `delta` changed from `min(1e-6 range, 0.01 eps)` to
`min(1e-6 range, 1e-3 eps)` because the first left no integral tolerance at eps = 1e-4 of the range (finding F17). See
[certified_recovery_theory.md](certified_recovery_theory.md).

### #1 Core (merge d6519ec, 2026-12-18; commits 3c7e3b7, 38b10e2, b382ed3, 586333e, cf979df, b64a60b, 155f2e6, 4c571d9)

Package scaffold, domains, region trees, the error-bounded quantizer, static-model entropy coding with `constriction`, the
description container, metrics, the codec registry and the Lorenzo codec with dual quantization and verify-and-escape. The
unit measured that the first contract (1.0.0) had no checksum: 300 random single-bit flips in the streams were refused in 283
cases and decoded silently to a wrong field in 17 (finding F15). Contract 1.1.0 (commit 4c571d9) adds a CRC-32 per stream,
written by the encoder and checked on read; all 300 flips are then refused. See [container.md](container.md).

## Origins

The design of the package is part of the product Tesela (https://github.com/fsantibanezleal/CAOS_Tesela). Its research was
run on 2026-12-18 in five streams (established codecs, learned codecs, domains and constraints, datasets, executive context)
with two probes: the decoder reproducibility probe (a sine-activation decoder differs between CPU and GPU by at most
$1.5\times10^{-7}$ of the value range, finding F10) and the conservative recovery probe (finding F11). The decisions are
traced to their sources in the research basis of the product design document and in [references.md](references.md).

Sources: `CHANGELOG.md`, `git log --merges` and `git log --oneline` of the repository at 0cdd97e, the unit reports engine-core,
engine-certify, engine-codecs, engine-learned, engine-anchor, engine-tessellation, engine-training and engine-platforms of
2026-12-18 (coordination records) and `plans/tesela/findings.md` (F10 to F24).
