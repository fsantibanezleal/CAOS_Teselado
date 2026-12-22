# Changelog

## [Unreleased]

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
