# Changelog

## [Unreleased]

## [0.01.006] - 2026-12-25

Published to PyPI as `teselado` 0.1.6.

### Added
- The parameter `value_order` (`"morton"`, default, or `"stored"`) of `sz3` and `zfp`: the order in which the values of a mesh or a point cloud are given to the library. The header records only `"stored"`.
- The parameter `side_order` (`"array"`, default, or `"reversed"`) of `sperr`. A header records `"array"`; one without the key is read as reversed.

### Changed
- `sperr` descriptions, alone and under `certified`, have other bytes than those of 0.01.005 (next entry). `side_order="reversed"` gives the earlier bytes. No other codec writes different bytes, and trained models stay current.

### Fixed
- `sperr` gave the library the sides of the field in the reverse order, so a field whose sides differ was compressed scrambled: 2.583 bits per value instead of 0.370 on the 128 x 96 test field at 1e-2, 8.716 instead of 4.813 on the 3D one at 1e-3 (issue 63). The bound held. Rates of `sperr` measured with earlier releases have to be measured again; the row of `docs/codecs.md` is. Descriptions of earlier releases decode to the same values (`tests/codecs/pinned/external-*`).
- The formulas of the README and of `docs/` are written in the two forms GitHub renders as they are (a fenced `math` block and the backtick inline form); 6 of 7 pages reached its renderer changed. `tests/test_docs_math.py` holds the forms (issue 58).
- The figures `architecture.svg` and `pipeline.svg` show the conserving offsets, the mechanism of the certified recovery since 0.01.004, and set no text under 12 px; `certified_projection.svg` is drawn again from computed values, with its axis label inside the drawing.
- `docs/codecs.md` says what the level ratio 2 of `running-budget` costs against finer ratios field by field: at most 1.0 percent on 70 of 72 pairs, 3.5 and 13.6 percent on two. The page gave 1.2 percent for a median.

## [0.01.005] - 2026-12-25

Published to PyPI as `teselado` 0.1.5.

### Added
- The parameter `decoder_precision` (`"double"`, default, or `"single"`) of every learned codec (`vqvae`, `fsq`, `rfsq`, `set-field`, `tessellation`, `ae-predictor`): the precision of the network from the symbols to the prediction. A header records `"double"`; one without the key is read as single. `teselado.residual_coding.read_params` and `LEARNED_IDS`.
- `LearnedCodec.decode` and `decode_prefix` take `device` (`"cpu"` or `"cuda"`, double precision only), and the wrappers' `decode` (and `decode_prefix` of `certified` and `tesela`) take `base_device`, passed to a learned base.

### Changed
- Learned descriptions are written in double precision by default: their header records it and their bytes differ from those of 0.01.004. `decoder_precision="single"` gives the earlier bytes. The state files, their hashes and the training fingerprints do not change.

### Fixed
- A learned codec, alone or under a wrapper, could exceed its bound on a processor with other instruction sets, because the decoder network rounds differently in float32 (issue 53). Descriptions of earlier releases decode as before.

### Documentation
- What a decode moves between platforms, measured on 226 descriptions of 52 trained models in both precisions, on an SSE4 process and on a graphics card (`docs/architecture.md`, data in `docs/data/decoder_precision_0_01_005.csv`).
- The header's own `crc32` of contract 1.2.0 in `docs/container.md`: the field and the check on read, which the page did not name.
- The origins of the Lorenzo predictor (Ibarria et al. 2003) and of dual quantization (Tian et al. 2020) in `docs/references.md`, `docs/codecs.md` and the docstrings.

## [0.01.004] - 2026-12-24

Published to PyPI as `teselado` 0.1.4.

### Added
- The parameter `residual_coding` (`"plain"` or `"adaptive"`) of `lorenzo`, `legendre`, `patch-pca`, `shape-gain-vq`, `set-field`, `vqvae`, `fsq`, `rfsq` and `tessellation`: the integers of the residual coded by their differences or by entropy classes named on a pruned tree, never longer than one static table. The new stream coder `ans-classes`, the module `teselado.residual_coding` (with `class_map`, which reads the leaves and classes of a payload), and the description contract 1.2.0 (additive). `LearnedCodec.variant` for the other learned codecs.
- The offset mechanism of `certified` and `tesela`: every region integral is held by the offset of the base codec's quantizer, with no projection, no transmitted targets, no tightened base and no refinement. Parameters `mechanism` (`"auto"`, `"offset"`, `"projection"`), `offset_count` and `offset_choice` (`"rate"`, `"smallest-error"`); the `offsets` stream (`ans-static` or packed `raw`); the core module `teselado.offsets`; `recovery_inputs` gains the key `mechanism` and, for the offsets, the prediction, codes, offsets and step.
- The codec `offset-grid`: the base with offsets chosen for rate alone and no tolerance, the reference for the price of conservation.
- The codec `running-budget`: each value's bound taken from the remaining error budget of its region (Jiao et al., doi:10.14778/3574245.3574255, Section 5.2), with the accumulated error taken by its absolute value. Parameters `level_base`, `early_share` and `tighten` (the global bound `eps' / 2**g` of the paper's Section 5.1; `"auto"`, the default, tries g from 0 to 8, further when tau is small, and keeps the fewest payload bits); streams `levels` and `residual`. A tau too close to the arithmetic guards raises `ValueError` with the tau that would do.
- The codec `restore`: a base codec at a finer bound, then source values stored exactly in every region out of tolerance (QPET, doi:10.14778/3742728.3742739, Section 5.4). Parameters `base`, `base_params` and `tighten` (`"auto"` tries half steps from 0 to 8, further when tau is small); stream `restored`.
- `Codec.residual_grid`, `residual_parts`, `residual_stream` and `residual_layout` on `lorenzo`, `legendre`, `patch-pca`, `shape-gain-vq`, `vqvae`, `fsq`, `rfsq`, `set-field` and `tessellation`.
- A `crc32` in every description header (description contract 1.2.0), public as `teselado.description.seal`: an altered header is refused by `from_bytes`, `validate`, `truncate` and every decoder. A description without it, written by 0.01.003 and earlier, is read as before.
- At most 65536 offsets per region: a larger count, given or computed from tau, raises `ValueError` with the count needed and the smallest tau served, and the decoder refuses it without allocating anything of that size.

### Fixed
- A header naming an unknown base codec raises `DescriptionError` in every wrapping codec, not `KeyError`.
- `tightened-bound` works over a trained base given by `with_base`, which built and then failed at every encode.
- `tau`, `delta`, `beta` and `tighten` accept numpy floating values such as `np.float32`.
- `certified` over a trained `tessellation` (`CertifiedCodec.with_base`) refused to encode with a `DescriptionError` whenever the tree guard of the base kept a fixed tree, because its header did not record that tree; `tesela` was not affected. Every wrapper now records the tree its base kept ([issue 43](https://github.com/fsantibanezleal/CAOS_Teselado/issues/43)).

### Changed
- A parameter of the mechanism that does not run is refused instead of ignored: `offset_count` or `offset_choice` with a parameter of the projection, `functionals=3` or a base without a residual grid; `target_prediction` given alone now selects the projection, and an explicit `offset_count` or `offset_choice` selects the offsets. `running-budget` refuses `base_params` other than its own and `offset-grid` refuses `tau` together with `offset_count`.
- The `rate` choice of the offsets measures its final candidates with the coder the base writes with, so over an adaptive base too it never writes more than `smallest-error`, nor more than the base plus a constant offsets stream where the zero offset conserves every region.
- The `vqvae` quantizer asks its dead-code reset with `dead_code_threshold_ratio`, the keyword the library supports (the same rule; `vector-quantize-pytorch>=1.34.1`).
- `tessellation`, and so `tesela`, code their residual with `residual_coding="adaptive"` by default: every tree is optimized priced on the codes and on their differences, the description is never larger than the plain one and encoding takes longer. Give `residual_coding="plain"` for the bytes of 0.01.003. Every other codec defaults to `"plain"` and writes the bytes it wrote. Trained states are unchanged.
- Default descriptions of `certified` over a base with a residual grid now use the offset mechanism and differ in bytes from those of 0.01.003; give `mechanism="projection"` (or any of `beta`, `anchor`, `offsets`) for the projection, which writes what 0.01.003 wrote plus `"mechanism": "projection"` in the header. Descriptions of earlier releases decode unchanged, and what `fit` trains is unchanged.
- Documentation: the certified recovery theory states the existence theorem of the conserving offsets with its proof, both mechanisms, their measured cost and related work; the tessellation theory covers the residual classes, the two prunings and what the guard keeps; two figures.
- Documentation: the payloads of every method that holds region integrals, measured on 77 validation fields of nine datasets at three bounds with this release, with the bits of every field in `docs/data/`.
- Documentation: the figures of the README and of `docs/` are those of release 0.01.003, or name the release they belong to, and cite public sources (tests of the repository, pull requests, issues, releases and papers); the development history covers releases 0.01.000 to 0.01.003.

## [0.01.003] - 2026-12-24

Published to PyPI as `teselado` 0.1.3.

### Added
- `teselado.training_abi.of(codec_id)`: the training fingerprint (number, release since) of one codec. It gives `(2, "0.1.3")` for `set-field` and `(TRAINING_ABI, TRAINING_ABI_SINCE)`, unchanged at `(1, "0.1.1")`, for every other id.

### Changed
- `set-field` trains on the patch deviations divided by their root mean square over the training fields (s, with s = 1 when every patch is constant), no longer by the value range: `fit` stores `lo = -s`, `hi = s`. On fields whose deviations are small against their range the network stayed at the patch means. Networks, checkpoint layout and description format are unchanged: a `set-field` model trained before keeps its stored range and decodes the same bytes, but it is stale for training (`training_abi.of("set-field")`). The other learned codecs train as before.

## [0.01.002] - 2026-12-22

Published to PyPI as `teselado` 0.1.2.

### Added
- Region grid offsets of the certified recovery: `Codec.value_grid` (True for `lorenzo`) and the `offsets` parameter of `certified` (1, 2, 4, 8, 16, 32 or `"auto"`, default `"auto"`). For a base that quantizes values on a uniform grid every region takes the grid offset (among K) that makes the base's weighted region-mean error smallest, so the region fits the box without refinement; the indices travel in the new `offsets` stream (after `anchor`, before the base streams) and the header records `offsets`. `"auto"` tries 1 and 16 inside every box-share and anchor trial (1 first, so a tie keeps the old choice); an explicit value above 1 on a base without a value grid raises `ValueError`. A header without `offsets` decodes as 1: descriptions of 0.01.001 decode unchanged. On the product's turbulent radiative layer fields (12 held-out fields) the rate as a multiple of plain Lorenzo's at relative bounds 1e-2, 1e-3, 1e-4 is 1.073, 1.044, 1.027 (1.480, 1.184, 1.094 with 0.01.001 on the same fields).
- `teselado.training_abi`: `TRAINING_ABI = 1` and `TRAINING_ABI_SINCE = "0.1.1"`, the fingerprint of what `fit` trains and how a checkpoint loads, with a test that pins the sources under `teselado/learned/`; models trained by 0.01.001 stay valid.
- The tree guard of the `tessellation` codec: the parameter `tree_guard` (bool, default true). With `adapt_tree` the encoder also codes the field with every fixed tree of its patch range (`p_min` to `p_max` on grids, `l_min` to `l_max` on meshes and point clouds) and returns the description with the fewest payload bits (a tie keeps the pruned tree, then the smaller patch), so a description codes at most the payload bits of every fixed tree of the range. A kept fixed tree is byte-identical to the fixed codec's description (header `adapt_tree: false` and its `fixed_patch`); `tree_guard=false` or `adapt_tree=false` writes the bytes of 0.01.001; a header without `tree_guard` decodes as before. `encode_with_record` gains the key `guard` (kept tree, patch and every candidate's payload bits). The certified recovery (`tesela`) routes its base encode through the guard and records the kept tree in the header's `base_params`. On the untrained fixture codec at 64 x 64 a localized bump codes 2736 payload bits against 5288 pruned at eps 1e-2 (4216 against 8528 at 1e-3); on 12 held-out turbulent radiative layer fields with the trained tessellation the pruned tree is kept at relative bounds 1e-2, 1e-3 and 1e-4, and the median encode takes 1.9 to 2.0 times as long. Encode runs the candidate passes of five trees on a grid instead of one: pass `tree_guard=False` for the single pass. `teselado.tessellate.fixed_patch_sizes` gives the sizes. The training fingerprint pin of `learned/tessellation.py` is updated; `TRAINING_ABI` is unchanged (encode-only).

### Changed
- `beta="auto"` tries 0.02, 0.035, 0.05, 0.08, 0.12 and 0.16 (was up to 0.08). The default of `offsets` is `"auto"`, so default descriptions of a value-grid base can carry the `offsets` stream and differ in bytes from 0.01.001's; pass `offsets=1` for the old structure. With `base` not on a value grid the header gains `"offsets": 1` only.

## [0.01.001] - 2026-12-22

Published to PyPI as `teselado` 0.1.1.

### Fixed
- Per-field (mesh) training: `fit` builds the structures of every distinct training and validation domain once, before the timed steps, and holds them for the run (the `DomainCache` bounds are raised and restored in a `finally`); `Domain.sha256()` is computed once per domain. Before, a fit over more than 64 meshes rebuilt a tessellation or tree for about four draws in five (seconds per step) and rehashed the mesh at every draw (10 ms at 160,000 values). Sampling and weights are unchanged.

### Added
- README: the PyPI and Zenodo badges, the archive DOIs in the status section and how to cite the package.

## [0.01.000] - 2026-12-22

First release, published to PyPI as `teselado` 0.1.0 (the manifest holds the version without the zero padding).

### Changed
- Python 3.11 or newer: Python 3.10 reached its end of life in October 2026, and the zfpy binding of the
  `codecs` extra publishes wheels only from Python 3.11.

### Added
- Documentation: the README in the section order of the repository standard and the `docs/` set (architecture, the theory of the certified recovery and of the tessellation, codecs, container, training, user guide, development history, references) with three diagrams in `docs/svg/`.
- Decoder platforms of the certified recovery: `CertifiedCodec.decode(..., backend="torch", device="cpu"|"cuda")` computes the projection in float64 with
  `teselado.learned.project.project_torch` (K = 1 exact, K = 3 semismooth Newton), beside the numpy reference; the core stays torch-free and
  a missing extra or device is an error.
- Training for the product's train stage: the record of `fit` gains `curve` (validation relative L2 at every evaluation), `train_seconds`,
  `eval_seconds` and, for `set-field` and `tessellation`, `val_rel_l2_mean` (the patch-mean reference); `fit` takes one domain per field
  (`domain` as a sequence, `val_domains`) for those two codecs, with per-domain structures in a 64-entry least-recently-used cache.
- Bound-targeted tessellation with certified prefixes: the `tessellation` codec (quad and k-d candidate trees pruned bottom-up on coded bits, a
  residual set-field network with patch-scale conditioning, per-patch per-prefix certified bounds) and the `tesela` certified codec on top of it;
  `Description.truncate`, a default `Codec.decode_prefix`, certified prefix propagation and `residual_codes`.
- `certified` mean-anchored base (`anchor`: `none`, `means` or `auto`, default `auto`): the description first carries
  the region means at step `2 beta eps` and the base codes the field minus that anchor, so the rate no longer pays for
  the base codec's frozen errors on near-constant backgrounds; `auto` keeps the smaller description, and descriptions
  without `anchor` still decode as `none`.
- Package scaffold, domains (grid, latlon, mesh2d, point cloud), region trees, the error-bounded quantizer,
  static-model entropy coding, the description container (contract description 1.0.0), metrics, the codec
  registry and the Lorenzo codec with dual quantization and verify-and-escape.
- Certified conservative recovery: the `certified` codec wraps any registered error-bounded base codec and holds the
  pointwise bound and every region integral on every decoder platform (box-constrained projection onto the quantized
  integrals, local refinement, in-process verification), with `project`, `feasible`, `regions_for` and
  `recovery_inputs`; the `lsq-projection` and `tightened-bound` constraint baselines; `bit_exact_decode` on the
  Lorenzo codec.
- `certified`: value-level marked refinement (only the fewest same-sign values of an infeasible region are re-coded) and
  the box share `beta="auto"` (the encoder keeps the share with the fewest payload bits), new default.
- Established codecs: `zstd` (lossless reference), `sz3`, `zfp` and `sperr` wrapped in the description container with
  verify-and-escape, and the patch codecs `patch-pca`, `shape-gain-vq` (trainable, with a hashed shared state) and
  `legendre`, each holding the pointwise bound through an error-bounded residual; `NotApplicableError`; the libraries
  are the optional extra `codecs`.
- Learned tokenizers (extra `learned`, registered by `import teselado.learned`): `vqvae`, `fsq`, `rfsq` (residual FSQ
  with `decode_prefix` and measured prefix bounds), `ae-predictor` (autoencoder or block-local Lorenzo
  prediction per 32 x 32 block) and `set-field` (set encoder, FSQ and a FiLM-conditioned sine decoder on grids, latitude-
  longitude grids, meshes and point clouds), each with an error-bounded residual, a hashed trainable state, `fit`
  with checkpoints (`save_checkpoint`, `load_checkpoint`) and a deterministic CPU decode path.
