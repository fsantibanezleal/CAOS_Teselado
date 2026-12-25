# Development history

Seven releases have been published, each on PyPI and archived on Zenodo under the concept DOI
[10.5281/zenodo.25512156](https://doi.org/10.5281/zenodo.25512156):

| Release | PyPI | Date | Version DOI |
|---|---|---|---|
| 0.01.006 | 0.1.6 | 2026-12-25 | under the concept DOI |
| 0.01.005 | 0.1.5 | 2026-12-25 | [10.5281/zenodo.25620149](https://doi.org/10.5281/zenodo.25620149) |
| 0.01.004 | 0.1.4 | 2026-12-24 | [10.5281/zenodo.25617768](https://doi.org/10.5281/zenodo.25617768) |
| 0.01.003 | 0.1.3 | 2026-12-24 | [10.5281/zenodo.25600705](https://doi.org/10.5281/zenodo.25600705) |
| 0.01.002 | 0.1.2 | 2026-12-22 | [10.5281/zenodo.25520518](https://doi.org/10.5281/zenodo.25520518) |
| 0.01.001 | 0.1.1 | 2026-12-22 | [10.5281/zenodo.25515018](https://doi.org/10.5281/zenodo.25515018) |
| 0.01.000 | 0.1.0 | 2026-12-22 | [10.5281/zenodo.25512157](https://doi.org/10.5281/zenodo.25512157) |

The entries below are grouped by release, newest first, from `CHANGELOG.md`, the merge commits of `develop`
(`git log --merges`) and the texts of the pull requests. Each entry says what changed and why, and points to the page
that holds the method.

## 0.01.006 (2026-12-25)

### #64 Release 0.01.006: the sides SPERR reads ([pull request 64](https://github.com/fsantibanezleal/CAOS_Teselado/pull/64))

PyPI 0.1.6. A review of the product's measurements found the `sperr` codec up to seven times above what SPERR writes on fields
whose sides differ: the HDF5 filter reads the sides of a chunk fastest first and was not told that numpy gives them slowest first
([issue 63](https://github.com/fsantibanezleal/CAOS_Teselado/issues/63)). The codec now gives the sides of the array and says so in
the header; a header without the key is read as it was written. The same review asked in which order `sz3` and `zfp` should take
the values of a mesh, and the answer depends on the mesh, so the order is a parameter.

### #62 What the level ratio of `running-budget` costs (merge fb29e1f, 2026-12-25; commit 6ec2e23; [pull request 62](https://github.com/fsantibanezleal/CAOS_Teselado/pull/62))

The page gives the cost field by field instead of one median.

### #59 Formulas and figures as written (merge 4d5ecd1, 2026-12-25; commit a2f534f; [pull request 59](https://github.com/fsantibanezleal/CAOS_Teselado/pull/59))

The formulas of the public pages are in the forms GitHub renders unchanged, held by a test, and the figures show the current
recovery ([issue 58](https://github.com/fsantibanezleal/CAOS_Teselado/issues/58)).

## 0.01.005 (2026-12-25)

### #55 Release 0.01.005 ([pull request 55](https://github.com/fsantibanezleal/CAOS_Teselado/pull/55))

PyPI 0.1.5, carrying #54 and the table of what a decode moves between processors, in both precisions
([architecture.md](architecture.md), decoder platforms). Trained models stay current: nothing that `fit` runs has changed its result.

### #54 Learned descriptions decode to the same field on another processor (merge 6ff5f3b, 2026-12-24; commits fcdbf07, f6a5d69, f2d7d53; [pull request 54](https://github.com/fsantibanezleal/CAOS_Teselado/pull/54))

The continuous integration of `main` failed on one runner after 0.01.004: a learned codec checked its bound against its own
decode, and its decoder network, in float32, rounds differently under other instruction sets
([issue 53](https://github.com/fsantibanezleal/CAOS_Teselado/issues/53)). The network from the symbols to the prediction now runs in
float64 and the header names the precision, so that earlier descriptions are read as they were written; a learned base can
decode on a graphics card. The origins of the Lorenzo predictor and of dual quantization are credited.

## 0.01.004 (2026-12-24)

### #50 Release 0.01.004 ([pull request 50](https://github.com/fsantibanezleal/CAOS_Teselado/pull/50))

PyPI 0.1.4, carrying #40, #41, #44, #45, #46 and #49. Trained models stay current: nothing that `fit` runs has changed its result.

### #49 Payloads measured on 77 validation fields (merge ecfcac7, 2026-12-24; [pull request 49](https://github.com/fsantibanezleal/CAOS_Teselado/pull/49))

Section 8.1 of the certified recovery page with the code of this release: every method that holds region integrals, the offsets
with no integral asked and the bases with classes, on nine public datasets at three bounds, with the bits of every field as data
files. The certified recovery wrote fewer bits than the other methods that hold both guarantees in 224 of the 231 pairs of field
and bound; the page names the seven others and why.

### #46 Corrections of an independent review (merge 6287049, 2026-12-24; commits 955789b, f9867cc, 14ffca3, e364ee6, 107a8c5, b0938e1, 2f94bc1, 57e8652, 0528245, b551633; [pull request 46](https://github.com/fsantibanezleal/CAOS_Teselado/pull/46))

A review by a reader other than the authors of the code attacked both guarantees with about 23,000 encodes and found no
violation. It found that an altered header could decode to a wrong field in silence, so every header is now sealed with its own
CRC-32; that the `rate` choice of the offsets was not measured with the coder an adaptive base writes with, so its final
candidates now are; and that `running-budget` lacked the search of the global bound its source describes, so `tighten` was
added and the tables were measured again (#49). Parameters of the mechanism that does not run are refused instead of ignored. The
`vqvae` quantizer states its dead-code threshold with the keyword its library supports; training is the same bit by bit.

### #45 Documents of the offsets and of the residual classes (merge d728f10, 2026-12-24; [pull request 45](https://github.com/fsantibanezleal/CAOS_Teselado/pull/45))

The existence theorem of the conserving offsets with its proof, both mechanisms, the measured cost against the published
methods, and the residual classes with what the tree guard keeps under them.

### #44 Residuals coded by differences and entropy classes (merge 61694f3, 2026-12-24; commits b62734a, a7f9120, 10d351a, b5cd262, 0f032f8; [pull request 44](https://github.com/fsantibanezleal/CAOS_Teselado/pull/44))

The residual of the codecs with a residual grid can be coded by its differences and by entropy classes named on a pruned
tree (`residual_coding`, description contract 1.2.0), since one table cannot follow the spread of the symbols over a field.
It is the default of `tessellation` and `tesela`. The wrappers record the tree their base kept: `certified` over a trained
tessellation refused to encode when the guard kept a fixed tree ([issue 43](https://github.com/fsantibanezleal/CAOS_Teselado/issues/43)). See
[tessellation_theory.md](tessellation_theory.md), sections 8.1 and 9.1.

### #41 Two published ways to hold a regional integral (merge 42ee6ee, 2026-12-24; commits 4535370, 11b85c2, 14daf97; [pull request 41](https://github.com/fsantibanezleal/CAOS_Teselado/pull/41))

`running-budget` gives each value the bound the remaining error budget of its region allows; `restore` codes at a finer
bound and stores the source values of the regions still out of tolerance. Both keep the pointwise bound and every region
integral, so the certified recovery is compared with methods that give the same guarantees.

### #40 Every region integral held by the offset of the quantizer (merge 30f9178, 2026-12-24; commits de7f49b, 5a4699a, 65dde36, 18f6f69, 83fd022, b7968b1, 41bf790, 2263b15; [pull request 40](https://github.com/fsantibanezleal/CAOS_Teselado/pull/40))

Where the base codec has a residual grid, the region's integral is held by one of K offsets of the quantizer, with no
projection, targets, tightened base or refinement. Why: a shifted grid sweeps a region's error through the tolerance while
every value keeps its bound, so conservation costs a small stream of indices; the projection of 0.01.003 cost 2 to 19
percent over plain Lorenzo on the fields where it was measured. `offset-grid` gives the reference for that price. See
[certified_recovery_theory.md](certified_recovery_theory.md), sections 2 to 4.

## 0.01.003 (2026-12-24)

### #31 Release 0.01.003 (merge bcdb5b7, 2026-12-24; [pull request 31](https://github.com/fsantibanezleal/CAOS_Teselado/pull/31))

Version strings, the changelog section and the README status lines of PyPI 0.1.3. The release carries #30. Models of every
other codec trained with 0.01.001 or later stay current; `set-field` models trained before decode the same bytes and should
be trained again.

### #30 set-field scales deviations by their own root mean square (merge 621eaf6, 2026-12-24; commits 363e349, 977a0fc, 3320f95; [pull request 30](https://github.com/fsantibanezleal/CAOS_Teselado/pull/30))

`set-field` divided the deviation of each patch from its mean by the value range of the training fields. Why the change:
where the deviations are small against that range the network stayed at its initial output, and 7 of 21 trained models
reproduced the patch means alone ([issue 29](https://github.com/fsantibanezleal/CAOS_Teselado/issues/29)). It now divides them by their root mean square over the training
fields, and the training fingerprint is stated per codec (`teselado.training_abi.of`): `set-field` is `(2, "0.1.3")`, every
other codec stays at `(1, "0.1.1")`. Measured in 3,000-step runs, which are not finished trainings (validation relative L2
over that of the patch means alone): PDEBench diffusion-reaction at patch 16 from 1.000 to 0.824, 0.777 and 0.686 (seeds 0,
1, 2), PDEBench shallow water at patch 8 from 0.803 to 0.348, AirfRANS pressure at leaf 256 from 1.081 to 0.840 (48
meshes). See [training.md](training.md).

## 0.01.002 (2026-12-22)

### #26 Release 0.01.002 (merge 4d0ef0a, 2026-12-22; [pull request 26](https://github.com/fsantibanezleal/CAOS_Teselado/pull/26))

PyPI 0.1.2, carrying the region grid offsets (#23) and the tree guard (#25).

### #25 Tree guard of the tessellation (merge d7f3eee, 2026-12-22; commits 20c6c1a, 446d8ef; [pull request 25](https://github.com/fsantibanezleal/CAOS_Teselado/pull/25))

With `adapt_tree`, `encode` codes the field with the pruned tree and with every fixed tree of the patch range and keeps the
fewest payload bits (`tree_guard`, default true). Why: the pruning minimizes an estimate of the coded bits, so on a field
with one localized feature the pruned tree could code more bits than a fixed one. On the untrained fixture codec at 64 x 64,
a localized bump codes 2736 payload bits guarded against 5288 pruned at eps 1e-2 of the range. On 12 held-out turbulent
radiative layer fields with a trained tessellation the pruned tree is kept at 1e-2, 1e-3 and 1e-4, and the median encode
takes about twice as long. See [tessellation_theory.md](tessellation_theory.md), section 6.

### #23 Region grid offsets, six box shares and the training fingerprint (merge c31ee0d, 2026-12-22; commits a853c1f, 05b2776, e38cd1a, 6b7eb34, 1b67209, dd46438; [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23))

`certified` gains `offsets` (1, 2, 4, 8, 16, 32 or `"auto"`): on a base that quantizes on a value grid each region takes the
grid offset with the smallest mean rounding error. `beta="auto"` widens to six shares, and `teselado.training_abi` states
what `fit` trains. Why: the rounding errors of a smooth field are spatially correlated, so most regions needed refinement
([issue 22](https://github.com/fsantibanezleal/CAOS_Teselado/issues/22)). On 12 held-out turbulent radiative layer fields the rate over Lorenzo at eps 1e-2, 1e-3 and 1e-4
of the range is 1.073, 1.044 and 1.027 (1.480, 1.184 and 1.094 with 0.01.001 on the same fields), worst error 0.9984 eps and
worst integral error 0.9889 tau. See [certified_recovery_theory.md](certified_recovery_theory.md), section 6.5.

## 0.01.001 (2026-12-22)

### #19 Release 0.01.001 (merge 5092bcf, 2026-12-22; [pull request 19](https://github.com/fsantibanezleal/CAOS_Teselado/pull/19))

PyPI 0.1.1, carrying the per-field training fix (#18) and the citation text of the README (#16).

### #18 Per-field training builds each domain's structures once (merge e165711, 2026-12-22; commit d10e756; [pull request 18](https://github.com/fsantibanezleal/CAOS_Teselado/pull/18))

`fit` builds the structures of every distinct training and validation domain once, before the timed steps, and
`Domain.sha256()` is computed once per domain. Why: with more than 64 meshes, a fit rebuilt a tessellation or tree for about
four draws in five (seconds per step) and rehashed the mesh at every draw. Sampling and weights are unchanged. On AirfRANS
meshes of 170,180 values (CUDA, 200 steps) a step took 66.5 ms for `set-field` and 33.1 ms for `tessellation`. See
[training.md](training.md).

### #16 Citation of the package (merge a7bac72, 2026-12-22; commit 9fab3c1; [pull request 16](https://github.com/fsantibanezleal/CAOS_Teselado/pull/16))

The README gains the PyPI and Zenodo badges, the archive DOIs and how to cite the package.

## 0.01.000 (2026-12-22)

First release, PyPI 0.1.0.

### #12 Release 0.01.000 (merge 5360a39, 2026-12-22; commit 650452a; [pull request 12](https://github.com/fsantibanezleal/CAOS_Teselado/pull/12))

`VERSION` 0.01.000, the changelog section, the README status lines and `tests/test_version.py`, which keeps the four places
that state the version equal.

### #10 Documentation (merge b7e73bf, 2026-12-22; commits 027b51b, 0cc2eb1; [pull request 10](https://github.com/fsantibanezleal/CAOS_Teselado/pull/10))

The README in the repository section order, the `docs/` set and three diagrams, before the first PyPI release. References
were checked against arXiv, Crossref and the PVLDB PDF.

### #9 Decoder platforms of the certified recovery (merge 0cdd97e, 2026-12-21; feature commit 945e6c4)

`CertifiedCodec.decode(..., backend="torch", device="cpu"|"cuda")` computes the projection in float64 with
`teselado.learned.project.project_torch`, beside the numpy reference. Why: the certified bound has to hold on the decoder
platforms the product measures (the CPU reference, the CUDA decoder, the browser), and a CUDA decoder is the place a
platform difference appears. The K = 1 exact solve and the K = 3 semismooth Newton were ported with the same constants (50
iterations, tolerance $`10^{-12}`$, Armijo $`10^{-4}`$); the per-region sums use `torch.segment_reduce` over a stable label
order, so the CUDA path has no atomics and is deterministic. The core stays torch-free.

Measured (`tests/learned/test_project_torch.py`): torch on CPU matches numpy to $`10^{-12}`$ of the range on every test field;
CUDA matches within the decoder tolerance `delta`; the bound and the integrals hold on both. Two notes: for
K = 3 a region whose target is out of reach has a multiplier that diverges (about $`10^{11}`$) and two correct implementations
then differ by $`5\times10^{-7}`$ in $`v`$ at values where $`\phi^T\lambda`$ crosses zero (measured by the authors with release
0.01.000), so only the bound is a contract there and the
codec makes such regions exact by refinement; and a zarr/numcodecs plugin of one test environment broke pytest at
start-up unless `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is set. See [architecture.md](architecture.md) (decoder platforms).

### #8 Training record and per-field domains (merge fe073c6, 2026-12-18; commits 8b0440c, 673f512, 332299e)

The record of `fit` gains `curve`, `train_seconds`, `eval_seconds` and, for `set-field` and `tessellation`, `val_rel_l2_mean`
(the patch-mean reference). `fit` takes one domain per field (`domain` as a sequence, `val_domains`), with per-domain
structures in a 64-entry least-recently-used cache. Why: the product's train stage must report whether a network beats the
patch means, and the mesh case has a different mesh in every field. A guard keeps pinned hashes platform specific: the
develop CI failed on `test_set_field_bytes_unchanged` after #7 because torch rounds differently across platforms
([pull request 8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8)). The pins depend on the torch thread count; they were recorded with 2 threads. See [training.md](training.md).

### #7 Bound-targeted tessellation and the `tesela` codec (merge 3e4c4c6, 2026-12-18; commits d5509db, 1f27eed, 5f70373, cfdde4b, f1b6815, ef511b7)

Quad and k-d candidate trees pruned bottom-up on coded bits,

```math
J^*(n) = \chi(n) + \min\big(\min_l J_{\rm leaf}(n,l),\ \textstyle\sum_{c} J^*(c)\big),
```

a residual set-field network with patch-scale conditioning, per-patch per-prefix certified bounds on a logarithmic grid, the
`tesela` certified codec on top of it, `Description.truncate`, a default `Codec.decode_prefix` and `residual_codes`. Why:
a fixed patch size spends the same symbols everywhere, and a truncated description should carry its own error bars. Measured
at that time ([pull request 7](https://github.com/fsantibanezleal/CAOS_Teselado/pull/7)): the estimate of the coded bits was 0.998 of the actual on a synthetic 128 x 384
field and the certified over measured bound had median 1.081 and maximum 1.085. The encode of `tesela` took 25.6 s there
(measured by the authors with release 0.01.000, before the tree guard), above the 20 s they aimed for. The network trained
for 300 CPU steps barely beat the patch mean on that field; on real fields with GPU training it did (measured by the authors
with release 0.01.000). Current figures: [tessellation_theory.md](tessellation_theory.md), section 9.

### #6 Mean-anchored base (merge 8b8cb47, 2026-12-18; commits 6a61402, d5c6c33, 673db63)

The `anchor` parameter of `certified` (`none`, `means`, `auto`, default `auto`): the description first carries the region
means at step $`2b`$ and the base codes the field minus that anchor. Why: on the first real case (a field that is mostly a
near-constant background) the certified recovery cost 2.59, 1.37 and 1.20 times Lorenzo's rate at three bounds (measured by
the authors with release 0.01.000 on 36 held-out fields), because Lorenzo's frozen errors on the background put every block
integral off by about 49 tolerances. With the anchor six fields measured 1.419, 1.189 and 1.080 against 2.438, 1.477 and
1.338 without it ([pull request 6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6)). A spec test that asked for a ratio of
0.6 on a synthetic field measured 0.688 and was kept as a strict expected failure, then replaced by a test at the measured
threshold (673db63). See [certified_recovery_theory.md](certified_recovery_theory.md) section 6.4.

### #5 Learned tokenizers (merge 9fdcfe8, 2026-12-18; commits 86be199, 0c8ddea, e648a67)

`vqvae`, `fsq`, `rfsq` (residual FSQ with `decode_prefix` and measured prefix bounds), `ae-predictor` (autoencoder or
block-local Lorenzo prediction per 32 x 32 block) and `set-field`, each with an error-bounded residual, a hashed trainable
state, `fit` with checkpoints and a deterministic CPU decode path; the `learned` extra (`torch>=2.4`,
`vector-quantize-pytorch>=1.34`, `einops>=0.8`). Why: the product compares discrete learned representations with the
established compressors under the same bound. Design decisions: the Lorenzo of `ae-predictor` is
block-local so blocks are independent; a layer norm sits before the FSQ head of `set-field` (without it the symbols
collapsed to one value); GroupNorm groups are `max(1, min(8, c // 8))`; `fit` clamps the warm-up to half the steps. See
[codecs.md](codecs.md).

### #4 Python 3.11 floor (merge ec7e3cb, 2026-12-18; commits cae9791, 08c501b, 301596d)

The engine requires Python 3.11 or newer and its CI tests 3.11 and 3.13. Why: the `zfpy` binding of the `codecs` extra
publishes wheels for CPython 3.11 to 3.15 only, its source build failed on the 3.10 runner (develop CI run 50317030567), and
Python 3.10 reached its end of life in October 2026 ([pull request 4](https://github.com/fsantibanezleal/CAOS_Teselado/pull/4)).

### #3 Established codecs (merge e09791d, 2026-12-18; commits 25cf1f0, 02f173e, e99c438)

`zstd` (lossless reference), `sz3`, `zfp` and `sperr` wrapped in the container with verify-and-escape; the patch codecs
`patch-pca`, `shape-gain-vq` (trainable, with a hashed shared state) and `legendre`, each holding the bound through an
error-bounded residual; `NotApplicableError`; the libraries as the extra `codecs`. A second round replaced the per-patch
entropy estimate of the Legendre degree choice by a field-level two-pass choice with leave-one-out and a guard against the
best uniform degree, because the first estimator picked degrees that did not pay off in the shared model (measured by the
authors with the development code of release 0.01.000: a 1D test field cost 8.78 bits per value against 3.96 for Lorenzo,
and 7.38 after the change). The SPERR filter fails and can crash on
1D arrays and on axes of size 1, so those are `NotApplicable`. See [codecs.md](codecs.md).

### #2 Certified conservative recovery (merge 1ffc8fa, 2026-12-18; commits 30c32d0, 154464c, 09ba536, a80e6df)

The `certified` codec (box-constrained projection onto the quantized region integrals, local refinement, in-process
verification), `project`, `feasible`, `regions_for`, `recovery_inputs`, and the `lsq-projection` and `tightened-bound`
baselines. The first design refined whole regions and measured a rate of 1.1484 times plain Lorenzo on a 256 x 256 power-law
field (measured by the authors with the development code of release 0.01.000), above the 1.10 gate set for it; the refinement
became value-level and marked, with a box share `beta="auto"`,
which measures 1.0468 (commit a80e6df). The default decoder tolerance `delta` changed from `min(1e-6 range, 0.01 eps)` to
`min(1e-6 range, 1e-3 eps)` because the first left no integral tolerance at eps = 1e-4 of the range. See
[certified_recovery_theory.md](certified_recovery_theory.md).

### #1 Core (merge d6519ec, 2026-12-18; commits 3c7e3b7, 38b10e2, b382ed3, 586333e, cf979df, b64a60b, 155f2e6, 4c571d9)

Package scaffold, domains, region trees, the error-bounded quantizer, static-model entropy coding with `constriction`, the
description container, metrics, the codec registry and the Lorenzo codec with dual quantization and verify-and-escape. The
first contract (1.0.0) had no checksum: 300 random single-bit flips in the streams were refused in 283
cases and decoded silently to a wrong field in 17 ([pull request 1](https://github.com/fsantibanezleal/CAOS_Teselado/pull/1)). Contract 1.1.0 (commit 4c571d9) adds a CRC-32 per stream,
written by the encoder and checked on read; all 300 flips are then refused. See [container.md](container.md).

## Origins

The design of the package is part of the product Tesela (https://github.com/fsantibanezleal/CAOS_Tesela). Its research was
run on 2026-12-18 in five streams (established codecs, learned codecs, domains and constraints, datasets, executive context)
with two probes, both run before release 0.01.000 and measured by the authors: the decoder reproducibility probe (a
sine-activation decoder differs between a GPU and a CPU by at most $`1.47\times10^{-7}`$ of its output range) and the
conservative recovery probe (see [certified_recovery_theory.md](certified_recovery_theory.md), section 8). The works the
methods rest on are in [references.md](references.md).

Sources: `CHANGELOG.md`, `git log --merges` and `git log --no-merges` of the repository at bcdb5b7, the
[releases](https://github.com/fsantibanezleal/CAOS_Teselado/releases), the Zenodo records of concept DOI
[10.5281/zenodo.25512156](https://doi.org/10.5281/zenodo.25512156), [issue 22](https://github.com/fsantibanezleal/CAOS_Teselado/issues/22), [issue 29](https://github.com/fsantibanezleal/CAOS_Teselado/issues/29) and
pull requests 1 to 31 of the repository, linked above or numbered in the entry headings.
