# Codecs

Every codec is registered under an id in `teselado.codecs` (`get(id, **params)`, `available()`). All of them are
error-bounded: `encode(values, domain, eps)` returns a [`Description`](container.md) whose decode is within `eps` of the
source at every value, because the base class decodes the streams in the same process and stores any value still outside
`eps` exactly in the `escapes` stream. The conserving codecs also take `tau`.

`available()` after `import teselado.codecs` and `import teselado.learned` lists exactly the 21 ids of the tables below.

| Id | Family | Extra | Domains | Bit-exact decode |
|---|---|---|---|---|
| `lorenzo` | Prediction | none | grid 1D to 3D, latlon, mesh2d, pointcloud | yes |
| `zstd` | Lossless reference | `codecs` | all | not applicable (lossless) |
| `sz3` | Prediction and interpolation | `codecs` | all | no |
| `zfp` | Block transform | `codecs` | all | no |
| `sperr` | Wavelet | `codecs` | grid and latlon with every axis at least 2 | no |
| `patch-pca` | Patch basis (trained) | none | grid 1D to 3D, latlon | no |
| `shape-gain-vq` | Patch codebook (trained) | none | grid 1D to 3D, latlon | no |
| `legendre` | Patch polynomial | none | all | no |
| `vqvae` | Learned, convolutional | `learned` | 2D grid, latlon | no |
| `fsq` | Learned, convolutional | `learned` | 2D grid, latlon | no |
| `rfsq` | Learned, convolutional, prefixes | `learned` | 2D grid, latlon | no |
| `ae-predictor` | Learned prediction | `learned` | 2D grid, latlon | no |
| `set-field` | Learned, set-based | `learned` | any 2D domain (grid, latlon, mesh2d, 2D point cloud) | no |
| `tessellation` | Learned, adaptive tiling, prefixes | `learned` | any 2D domain | no |
| `certified` | Conserving wrapper | none (torch backend: `learned`) | all | via base |
| `tesela` | Conserving wrapper on `tessellation` | `learned` | any 2D domain | no |
| `lsq-projection` | Constraint baseline | none | all | via base |
| `tightened-bound` | Constraint baseline | none | all | via base |
| `running-budget` | Constraint baseline | none | all | no |
| `restore` | Constraint baseline | none | all | via base |
| `offset-grid` | Offsets chosen for rate (no tolerance) | as the base | where the base has a residual grid | via base |

A codec outside its domains raises `NotApplicableError` with the reason. "Bit exact" means `bit_exact_decode = True` on the
class: the decode uses integer arithmetic only. A learned codec has `bit_exact_decode = False`; in double precision (its
default) another processor differs only by rounding of float64, far below the decoder tolerance, and in single precision
it may differ by more (see [architecture.md](architecture.md), decoder platforms).

The common stream is the last pair of every error-bounded codec: `residual` (the dual-quantized difference between the
source and the prediction at `eps`, ANS coded) and `escapes` (values the codec could not hold, empty when none). Measured
escapes: zero bytes for every codec on every field of the rate table below (release 0.01.003); `tests/codecs/test_external.py`
and `tests/codecs/test_patch_codecs.py` assert it on their 2D fields.

## Prediction and entropy coding

### `lorenzo`

Dual quantization, `q = rint(x / (2 eps))` as int64 (it raises `ValueError` beyond $`2^{52}`$, a bound too fine for float64),
then the first difference along every axis (the Lorenzo predictor by inclusion-exclusion in 1D, 2D and 3D, exact in int64).
Meshes and point clouds are scanned in `point_order(domain)` (Morton order) and use the 1D form. Decoding is a cumulative
sum along each axis. The predictor is that of reference 52 of [references.md](references.md), the quantization before the
prediction that of reference 53, the error-bounded structure that of reference 1.

* Parameters: `order` = 1 (the only value).
* `value_grid = True`: every value it does not escape decodes to exactly $`2\varepsilon\operatorname{rint}(x / 2\varepsilon)`$, which is what lets the projection of `certified` shift its grid per region (`offsets`).
* `residual_grid = True` (also `legendre`, `patch-pca`, `shape-gain-vq`, `vqvae`, `fsq`, `rfsq`, `set-field` and
  `tessellation`): every value it does not escape decodes to `cast(p + 2 eps q)`, `p` a prediction rebuilt without the
  codes `q`. `residual_parts(description, domain)` returns `(p, q)`, `residual_stream(q, domain)` the `residual` stream
  of given codes and `residual_layout(domain)` what the entropy coder sees (`None`: the codes; for `lorenzo`, and for
  any codec with `residual_coding="adaptive"`, the scan layout over which differences are taken). The external codecs and the wrappers have no residual grid and raise `ValueError`.
* `residual_coding`: `"plain"` (default) or `"adaptive"` ([Coding the residual](#coding-the-residual)).
* Streams: `residual` (role residual, coder ans-static or ans-classes), `escapes`.
* Guarantee: $`|x - \hat x| \le \varepsilon`$, verified by the base class; with $`\varepsilon`$ below one ulp of the source dtype the
  values that cannot be represented go to the escapes.

### `zstd`

The lossless reference: the raw little-endian values in a zstandard frame (level 19). Rate is 8 times the compressed bytes. It
exists to give the scale of the rate, not as a product feature.

* Parameters: `level` = 19. Stream: `lossless` (role lossless, coder zstd), `escapes`. Extra: `codecs` (`zstandard`).

### `sz3`, `zfp`, `sperr`

The established compressors of reference 2, 3 and 4, wrapped in the container. Each compresses the field, the base class
decodes it and escapes any value still outside `eps` in the source dtype. A mesh or a point cloud is passed to the library as
a 1D array, along `point_order(domain)` (the Morton order of its points) or in the order its values are stored.

| Id | Mode | Notes |
|---|---|---|
| `sz3` | absolute error at `eps` | Through `pysz` |
| `zfp` | fixed accuracy, tolerance `eps` | The mode is conservative: the measured error is 0.19 to 0.34 of `eps` on the fields of the rate table below (release 0.01.003) |
| `sperr` | point-wise absolute at `eps`, through the HDF5 filter, which is told the sides of the array | A 1D array, or any array with an axis of size 1, makes the filter fail and can crash the process, so the codec raises `NotApplicableError` for `ndim < 2` and for any axis below 2 |

Parameters:

* `value_order` of `sz3` and `zfp`: `"morton"` (default) or `"stored"`, the order of the values of a mesh or a point cloud.
  Neither wins on every field: at 1e-3 SZ3 takes 12.444 bits per value along Morton and 11.838 as stored on `mesh2d` of
  the table below, 10.686 and 11.909 on `pointcloud`, so a comparison chooses on fields it does not report. A grid has one
  order and the parameter changes nothing there. The header records only `"stored"`.
* `side_order` of `sperr`: `"array"` (default) or `"reversed"`. HDF5 names the sides of an array slowest first and the filter
  reads them fastest first unless it is told so. Releases up to 0.01.005 did not tell it: a field whose sides differ reached
  the library scrambled and cost 1.4 to 7 times the bits on the grids of the table below, with the bound held
  ([issue 63](https://github.com/fsantibanezleal/CAOS_Teselado/issues/63)). The header records `"array"`; one without the key
  is read as `"reversed"`, also in the `base_params` of `certified`, so earlier descriptions decode to the same values.

Streams: `external` (role external, coder external), `escapes`. Extra: `codecs` (`pysz`, `zfpy`,
`hdf5plugin`, `h5py`). The libraries are imported when the codec is constructed; a missing one raises `ImportError` naming
`pip install teselado[codecs]`.

## Coding the residual

`lorenzo`, `legendre`, `patch-pca`, `shape-gain-vq`, `set-field`, `vqvae`, `fsq`, `rfsq` and `tessellation` (hence
`tesela`, through its base) take the parameter `residual_coding`. It is a choice of the encoder: the payload says which
form it has, so a decoder built with either value reads either, and the state of a trained codec does not depend on it.
The header records it only when it is not `"plain"`. `ae-predictor` writes its residual block by block and has no such
parameter.

* `"plain"` (the default everywhere but `tessellation`): one `ans-static` table over the codec's natural symbols, the
  first differences of the codes for `lorenzo` and the codes themselves for the others. These are the bytes of earlier
  releases.
* `"adaptive"` (the default of `tessellation`): the shortest of the plain form; one table over the other symbols (the
  differences of a patch codec's codes, or the codes of `lorenzo`); classes over the codes; classes over the differences.
  It is never longer than the plain form.

**Method.** Neighbouring codes of a patch codec's residual often stay correlated, which first differences along every axis
remove, and the spread of the symbols often changes across a field, which one table cannot follow. With classes, each
class has its own static table and a tree over the array names the class of every region
([byte layout](container.md#the-classed-residual-ans-classes)). The search clips the symbols to -40..40 and counts them
in the finest cells, then up the levels. For 2, 4 and 8 classes, and for the second and the fourth level as the start, the
nodes of that level are classed by the quantiles of their mean magnitude; then up to eight rounds estimate each class's
table from its symbols, price every node under every class, prune the tree bottom-up (a leaf costs the bits of its symbols
under its cheapest class plus the bits of naming that class, and every node above the finest level one bit for its flag),
re-estimate the class frequencies, and stop when no cell changes its class. The candidate with the fewest real bytes is
written. The costs are fixed-point integers, so the encoder is deterministic.
`teselado.residual_coding.class_map(data, layout)` reads from a payload alone, without decoding its symbols, which symbols
it codes, how many classes it has and the box and class of every leaf.

The ideas are known and credited: choosing a predictor or table class per quadtree leaf on coded bits, with alternating
re-fitting, is in Matsuda's minimum rate predictors for lossless images
(https://www.rs.tus.ac.jp/matsuda-lab/matsuda/mrp/index.html); pruning a tree and clustering under a rate cost are due to
Chou, Lookabaugh and Gray (doi:10.1109/18.32124, doi:10.1109/29.17498); CliZ switches entropy trees over a map for climate
fields (doi:10.1109/IPDPS57955.2024.00044); differences of a learned model's residual are in Zhu, Ranka and Rangarajan
(arXiv:2606.05389).

Under `"adaptive"` the tessellation optimizes every tree it tries twice, its node costs priced on the codes and on their
differences, and keeps the description with the fewest payload bits (a tie keeps the pruned tree priced on codes, then the
pruned one priced on differences, then the smaller patch). The network pass that gathers a tree's node data runs once for
both; the final prediction and the decode check run for each tessellation chosen. The description is therefore
never larger than the plain one of the same field, at the cost of more encoding time. The `estimate_by_stream` of a record
remains an estimate under one table per stream. The offsets of `certified` are priced on the differences when the base is
adaptive.

## Patch codecs

The patch codecs cut a regular array into patches of `patch` values per axis (edge patches are zero padded for the fit and
partial in the coding), code the patch mean apart and an approximation of the deviation, and finish with the error-bounded
residual. They are pure numpy.

### `patch-pca` (trainable)

Patch means, then the leading principal directions of the mean-removed patches, then the residual. `fit` keeps the right
singular vectors (float64, sign fixed so the largest entry is positive) of the mean-removed training patches. For each
field the encoder tries every number of components $`k \in \{0,1,2,4,8,16,32\}`$ up to `max_components` and every coefficient
step in $`\{0.5, 1, 2, 4\}\times\varepsilon\times\text{patch}`$ and keeps the pair with the fewest payload bits, written in the
two-byte `side` stream.

* Parameters: `patch` = 8, `max_components` = 32 (and `state_sha256` once a state is loaded).
* Streams: `side` (raw), `symbols.mean`, `symbols.coef`, `residual`, `escapes`.
* Domains: grid 1D to 3D and latlon, not meshes or point clouds.

### `shape-gain-vq` (trainable)

Shape-gain vector quantization: the patch mean, a gain $`\hat g = \operatorname{round}(g / (\varepsilon P))`$ and the codeword of
largest inner product, prediction $`\hat m + \hat g \cdot \text{codeword}`$, then the residual. `fit` runs the generalised Lloyd
algorithm (`quantize.lloyd`, reference 23) with $`2^{\text{codebook\_bits}}`$ codes on the unit-norm mean-removed training patches
and renormalizes the codewords, so the inner-product choice is the nearest codeword. A patch whose gain code is zero carries
no shape, so `symbols.index` holds one index per patch with a non-zero gain. `fit` raises `ValueError` naming the shortfall
when there are fewer such patches than codes.

* Parameters: `patch` = 8, `codebook_bits` = 8.
* Streams: `side` (empty), `symbols.mean`, `symbols.gain`, `symbols.index`, `residual`, `escapes`.
* Domains: grid 1D to 3D and latlon.

### `legendre`

Tensor Legendre polynomials on every patch of a grid or latlon (partial edge patches included, points
`linspace(-1, 1, n)` per axis) and on every k-d leaf of a mesh or point cloud
(`KdTree(points, leaf_size=patch * patch)`, bounding box mapped to $`[-1,1]`$). Per patch the degree $`d \in 0..`$`max_degree`
is written in `side`, lowered where the patch has fewer points than coefficients. Coefficients are the least-squares
projection on the orthonormalized basis, quantized with step $`\varepsilon\sqrt{n}/4`$ for a patch of $`n`$ values: an error of at
most half a step in each of $`m`$ orthonormal coefficients gives a per-value error with rms
$`\text{step}\sqrt{m/n}/\sqrt{12} \approx 0.07\,\varepsilon\sqrt{m}`$, absorbed by the residual stage, so the step sets only the
rate. The encoder chooses the degrees in three passes with field-level static models (pass 0 per patch, passes 1 and 2
with leave-one-out and a 20-bit table cost for a code no other patch uses) and writes the smaller of that choice and the
best uniform degree, priced with the real coder, so it is never larger than its own fixed-degree ablation.

* Parameters: `patch` = 8, `max_degree` = 4, optional `fixed_degree` (recorded only when set).
* Streams: `side` (degrees), `symbols` (coefficients), `residual`, `escapes`.
* Exactness: a field that is a polynomial of degree at most `max_degree` on every patch has a zero residual (test of the
  exactness of the fit).

### Measured rates of the codecs above

Payload bits per value on the synthetic fields of the repository's codec tests, measured by the authors with release
0.01.003, and the row `sperr` with release 0.01.006. Each cell is `fitted(codec, domain)` encoding `field_for(domain)` on `make_domain(kind)`, all three from
[`tests/codecs/codec_cases.py`](../tests/codecs/codec_cases.py), with eps as the fraction of the value range shown
(`field_for` adds 1 percent noise; `grid2` is 128 x 96, `grid1` 1000 values, `grid3` 20 x 18 x 17, `latlon` 45 x 60,
`mesh2d` 396 nodes, `pointcloud` 700 points; `shape-gain-vq` uses 5 codebook bits). These are test fields, not the product's
cases.

| codec | grid2 1e-2 | grid2 1e-3 | grid2 1e-4 | grid1 1e-3 | grid3 1e-3 | latlon 1e-3 | mesh2d 1e-3 | pointcloud 1e-3 |
|---|---|---|---|---|---|---|---|---|
| lorenzo | 1.383 | 3.107 | 6.589 | 3.960 | 3.131 | 3.591 | 15.960 | 11.977 |
| zstd (float64) | 61.424 | 61.424 | 61.424 | 60.984 | 61.763 | 61.701 | 62.566 | 62.000 |
| sz3 | 0.667 | 3.459 | 7.056 | 4.912 | 6.098 | 3.893 | 12.444 | 10.686 |
| zfp | 5.651 | 8.651 | 11.651 | 12.800 | 11.116 | 9.505 | 14.869 | 14.354 |
| sperr | 0.370 | 3.376 | 6.652 | n/a | 4.813 | 4.047 | n/a | n/a |
| patch-pca | 1.068 | 2.539 | 5.908 | 4.760 | 2.892 | 4.367 | n/a | n/a |
| shape-gain-vq (5 bits) | 1.360 | 4.077 | 7.884 | 5.344 | 4.080 | 5.476 | n/a | n/a |
| legendre | 0.760 | 3.273 | 7.541 | 7.384 | 7.043 | 4.207 | 11.879 | 8.766 |

The maximum error over eps was at most 1.000 for every codec in those runs (zfp 0.19 to 0.34). Legendre is above Lorenzo on
1D and 3D grids because every coefficient of a noisy field is a distinct large integer that pays its table entry
([pull request 3](https://github.com/fsantibanezleal/CAOS_Teselado/pull/3)). In the table it is below Lorenzo on mesh2d,
pointcloud and grid2 at 1e-2.

## Learned codecs

All learned codecs are `LearnedCodec`s (module `teselado.learned.base`): they hold a trained network as shared state, saved in a
canonical byte format whose SHA-256 is the `state_sha256` in every header and checked at decode; they are trained with `fit`
([training.md](training.md)); the weights are shared decoder state and are not counted in the payload (the product reports
them as `model_bytes`). Every forward pass inside `encode` and `decode` on the CPU runs deterministically. Every learned
codec takes `decoder_precision` (`"double"`, default, or `"single"`), the precision of the passes from the symbols to the
prediction; the encoder's symbol choice is float32. A header records `"double"`; without the key it is read as
`"single"`. `decode` and `decode_prefix` take `device` (`"cpu"` or, in double precision, `"cuda"`). The
residual stage makes the bound hold whatever the network predicts, so an untrained network (`init_untrained`) still holds the
bound at an untrained rate. `bit_exact_decode = False`: equality across machines is measured, not proven.

| Id | Architecture | Parameters (defaults) | Streams |
|---|---|---|---|
| `vqvae` | Convolutional encoder, EMA vector quantizer (decay 0.99, k-means init, dead-code replacement, commitment 0.25, straight-through), mirrored decoder; reference 13 | `downsample` 8, `width` 64, `latent_dim` 32, `codebook_size` 512, `decoder_precision` `"double"` | `symbols`, `residual`, `escapes` |
| `fsq` | The same convolutional shell with finite scalar quantization, levels [8, 5, 5, 5] (1000 codes), no codebook; reference 14 | `downsample` 8, `width` 64, `latent_dim` 4, `levels` [8, 5, 5, 5], `decoder_precision` `"double"` | `symbols`, `residual`, `escapes` |
| `rfsq` | Residual FSQ, 4 stages, trained with random stage dropping so every prefix decodes; reference 15 | as `fsq` plus `num_quantizers` 4, `decoder_precision` `"double"` | `symbols.q0` to `symbols.q3`, `residual`, `escapes`; `prefixes` in the header |
| `ae-predictor` | Blocks of 32 x 32, a small autoencoder to 16 latent values quantized with `latent_step`; per block the cheaper of the block-local Lorenzo predictor and the autoencoder prediction; reference 16 | `block` 32, `width` 32, `latent_dim` 16, `latent_step` 0.05, `decoder_precision` `"double"` | `select`, `symbols`, `residual`, `escapes` |
| `set-field` | Fixed tessellation (`patch` x `patch` blocks, or k-d leaves of at most `leaf` points); set encoder, FSQ to one symbol per patch, FiLM sine decoder, patch means coded apart | `patch` 16 (studied 8, 16, 32), `leaf` 256 (studied 64, 256, 1024), `width` 128, `siren_width` 64, `decoder_precision` `"double"` | `symbols`, `side`, `residual`, `escapes` |
| `tessellation` | Adaptive tiling and per-patch levels by optimal pruning, residual set-field network, certified prefixes ([tessellation_theory.md](tessellation_theory.md)) | `width` 128, `siren_width` 64, `n_quantizers` 4, `fsq_levels` [8, 8, 8, 5, 5, 5], `p_max` 64, `p_min` 8, `l_max` 1024, `l_min` 64, `adapt_tree` true, `tree_guard` true (with `adapt_tree`, also code every fixed tree of the patch range and keep the description with the fewest payload bits), `adapt_levels` true, `fixed_patch`, `fixed_levels` (none), `iterations` 2, `residual_coding` `"adaptive"`, `decoder_precision` `"double"` | `tree`, `levels`, `means`, `gains`, `bounds`, `symbols.q0`..., `residual`, `escapes`; prefixes in the header |

Notes on the learned codecs:

* `rfsq` records in the header, for every prefix, the payload bits and a measured bound (the prediction without the
  residual) rounded up on the grid $`\varepsilon\,2^{k/8}`$; bounds never increase with the level.
* The convolutional codecs pad a field to a multiple of `downsample` (reflection on grids; circular in longitude and
  replicated in latitude on latlon grids). 1D and 3D grids and meshes raise `NotApplicableError`.
* `ae-predictor` Lorenzo is block-local (zero ghost cells), so blocks are independent.
* In `set-field` the network input and output are deviations from the quantized patch mean divided by $`s`$, their root mean
  square over the training fields ([training.md](training.md), "The scale of each codec family"; the state stores
  $`(\text{lo}, \text{hi}) = (-s, s)`$, and a state written by an earlier release stores the value range and decodes unchanged);
  a layer norm sits before the FSQ head (without it the symbols collapsed to one value in training).
* Peak CUDA memory of the default configurations in training, measured with release 0.01.000 on an RTX 4070 Laptop:
  0.08 to 0.72 GiB for `vqvae`, `fsq`, `rfsq`, `ae-predictor` and `set-field`
  ([pull request 5](https://github.com/fsantibanezleal/CAOS_Teselado/pull/5)) and about 420 MiB for `tessellation`
  ([pull request 7](https://github.com/fsantibanezleal/CAOS_Teselado/pull/7)); `test_memory_budget_on_cuda` in
  `tests/learned/` asserts the budget.

## Conserving codecs

| Id | What it does | Parameters (defaults) | Streams |
|---|---|---|---|
| `certified` | Any base codec plus a recovery that holds every region integral: the offset of the base's quantizer per region, or the box-constrained projection onto the quantized region integrals ([theory](certified_recovery_theory.md)) | `base` `lorenzo`, `base_params`, `beta` `"auto"` (0.02 to 0.16, six values), `anchor` `"auto"`, `offsets` `"auto"` (1, 2, 4, 8, 16, 32; more than 1 only on a base with `value_grid`), `regions` `blocks`, `block` 16, `functionals` 1, `target_prediction` (`base` for a bit-exact base, else `neighbors`), `delta` (`min(1e-6 range, 1e-3 eps)`), `mechanism` `"auto"`, `offset_count` none, `offset_choice` `"rate"` | offset mechanism: `base.<stream>`..., `offsets` (unless the count is 1). Projection: `anchor` (with `anchor="means"`), `offsets` (with `offsets` above 1), `base.<stream>`..., `targets`, `refine`, `refine.positions`, `refine.residual` |
| `tesela` | `certified` with `tessellation` as the base; the network state lives in the base (`fit`, `init_untrained`, `load_state`, `save_state`, `with_base`) | as `certified`, `base` `tessellation`, `target_prediction` `neighbors` | as `certified`, base streams `base.tree`, ... |
| `lsq-projection` | The equality-constrained least-squares correction of the base reconstruction (a uniform shift of $`r_k/W_k`$ per region for K = 1); keeps the integrals, does not keep the pointwise bound | `base`, `base_params`, `regions`, `block`, `delta`, `functionals`, `target_prediction` | `base.<stream>`..., `targets` |
| `tightened-bound` | The base codec at `min(eps, (tau - delta W_max) / W_max)`; the pointwise bound alone implies every region integral within `tau`; no side streams | `base`, `base_params`, `regions`, `block`, `delta` | `base.<stream>`... |
| `running-budget` | Every value gets the bound that the remaining budget of its region allows; the level of the bound is coded ([below](#running-budget)) | `level_base` 2.0, `early_share` 1.0, `tighten` `"auto"`, `regions`, `block`, `delta` | `levels`, `residual` |
| `restore` | The base codec at a finer bound, then source values stored exactly in every region out of tolerance ([below](#restore)) | `base` `lorenzo`, `base_params`, `tighten` `"auto"`, `regions`, `block`, `delta` | `base.<stream>`..., `restored` |

### The two mechanisms of `certified`

`mechanism` is `"auto"` (default), `"offset"` or `"projection"`, and the header records the one taken (a header without
it is a projection, so descriptions of earlier releases decode unchanged). `"auto"` takes the projection when
`functionals` is 3, when the base has no residual grid, when the offset count exceeds 4096, or when `beta`, `anchor`,
`offsets` or `target_prediction` is given (see below); the offsets otherwise. `"offset"` asked where it cannot run raises
`ValueError` saying why.

With the offsets the base runs at `eps_q = eps - delta - slack` and every region takes one of `K` offsets
`(j - floor(K/2)) 2 eps_q / K` of its quantizer: `q = rint((u - p - o) / (2 eps_q))` and the decoder computes
`p + (2 eps_q q + o)`. With `K = floor(eps_q W_max / tau') + 1` some offset keeps each region integral within `tau'`
(`tau` less the margins for `delta` and the arithmetic); the statement and its proof are in the docstring of
`teselado.offsets`. Nothing is projected, transmitted as a target or refined, and the pointwise bound is that of the base.
`offset_count` replaces `K` (a smaller one that leaves a region without a conserving offset raises `ValueError` naming
the region and the count); `offset_choice` is `"rate"` (the conserving offset that codes cheapest) or
`"smallest-error"` (the one with the smallest region error). Both are encoder decisions: the decoder reads only `K` and
the indices. The `"rate"` choice ends by measuring three assignments with the coder the base writes its residual with,
offsets stream included, and keeps the smallest: every region on its conserving offset closest to the centre of the grid,
every region on its smallest error, and the best one of its own passes. So, for any base with a residual grid and either
residual coding: where the centre offset (zero) conserves every region, the payload is never above that of the base at
`eps_q` plus a constant offsets stream; and `"rate"` never writes more payload than `"smallest-error"`.

`offset-grid` (parameters `base`, `base_params`, `regions`, `block`, `delta`, `offset_count`) codes the same way with
the offsets chosen for rate alone and no tolerance: the description has no conservation record and only the pointwise
bound holds. With `offset_count` none it needs `tau` and takes the count `certified` would, so the two differ only in the
constraint.

Which mechanism a parameter belongs to, and what naming it does:

* `beta`, `anchor`, `offsets` (a value other than `"auto"`) and `target_prediction` belong to the projection: under
  `"auto"` any of them selects it, `target_prediction` given alone too. `"offset"` refuses them.
* `offset_count` and `offset_choice` belong to the offsets: under `"auto"` an explicit one selects the offsets, whatever
  the count up to the limit. Given together with any of `beta`, `anchor`, `offsets` or `target_prediction`, with
  `functionals=3`, over a base without a residual grid or with `mechanism="projection"`, they raise `ValueError` naming
  them.
* No encoder writes, and no decoder reads, more than 65536 offsets. A count above that, given or computed from `tau`,
  raises `ValueError` with the count this `tau` needs and the smallest `tau` the limit serves; the projection serves any
  `tau`. `"auto"` takes the projection above 4096 offsets when neither offset parameter was given.
* `running-budget` refuses `base_params` other than those its header records, and `offset-grid` refuses `tau` together
  with `offset_count` (it takes `tau` only to set the count).
* Numbers (`tau`, `delta`, `beta`, `tighten`) may be any real number, a numpy scalar such as `np.float32` included; the
  header records `float(value)`.

### Parameters of the projection

The `offsets` parameter of `certified` is 1, 2, 4, 8, 16, 32 or `"auto"`; it needs a base whose class has `value_grid = True` (`Codec.value_grid`, False by default) and an explicit value above 1 on any other base raises `ValueError` naming it, `"auto"` meaning 1 there. The chosen value is recorded in the header (`codec.params.offsets`); a header without it decodes as 1, so descriptions of the release before offsets decode unchanged. The stream `offsets` holds the index of every region's grid offset and sits after `anchor` and before the base streams; with `offsets` or `anchor="means"` the base codes a float64 field, recorded in `anchor_base`. `beta="auto"` tries 0.02, 0.035, 0.05, 0.08, 0.12 and 0.16.

`encode(values, domain, eps, *, tau, ...)` requires `tau`. The header's `conservation` object records `tau`, the region kind, the
number of regions and the weight kind. The baselines exist only to be measured against `certified` (the rates of `lsq-projection` and
`tightened-bound` and the failure of the former on the pointwise bound are in the certified theory page).

## Two published ways to hold regional integrals

`running-budget` and `restore` give the same two guarantees as `certified`: every value within `eps` and every region
integral within `tau`, both checked by the encoder on its own decode before it returns. They are written from the papers,
with no code of their authors; the predictor, the entropy coder and the search are ours, so their rates are not those
of the authors' compressors. Both take `tau`, work on every domain kind and record the same `conservation` object as
`tightened-bound`. In what follows `eps' = eps - delta - slack` and `tau_p` is `tau` less the margins for `delta` and
the arithmetic.

### `running-budget`

Jiao, Di, Guo, Zhao, Tian, Tao, Liang and Cappello, PVLDB 16(4):697-710, Section 5.2 and Algorithm 1,
doi:10.14778/3574245.3574255. Values are visited in C order on grids and along `point_order(domain)` on meshes and point
clouds, and predicted by the first-order Lorenzo predictor of the values already decoded (zero outside the domain). With
`e_k` the sum of `w (v - u)` over the values of region k already visited, the bound of a value is
`b = (tau_p - |e_k|) / (remaining weight of k, this value included)`, cut to the global bound `eps' / 2**g` (`tighten`,
below) and rounded down to a level `(eps' / 2**g) level_base**-m`. The integer `m` goes to the stream `levels`, `q = rint((u - p) / (2 b))` to the stream `residual`
(both `ans-static`), and `v = p + 2 b q`. There is no `escapes` stream.

* Parameters: `level_base` = 2.0 (any number above 1; the authors use 2); `early_share` = 1.0, the rule of the paper, or
  2.0, which doubles `b` while more than half of the region's weight remains (the rule of the authors' plain-average
  class). `base` is not used: a base other than the default is refused, and so are `base_params` other than the default.
* `tighten` is the global bound, which Section 5.1 of the paper sets by halving it until the compression ratio drops, on a
  sample. Here `"auto"` (default) encodes at g = 0, 1, ..., 8 on the whole field, and further when `tau` is small, up to the
  first g with `eps' / 2**g <= tau_p / W_max` (there no value needs a level, and a larger g only refines). It keeps the fewest
  payload bits, a tie keeping the smaller g, so the result is never larger than without the halvings; a number g (0 to 52) fixes it. The
  header records g and the decoder starts its levels at `eps' / 2**g`. A g whose bound is at or below the arithmetic
  floor, or too fine for float64, is skipped under `"auto"` and refused when it was asked for.
* Why both hold: `|v - u| <= b <= eps'`; and `|e_k| <= tau_p` stays true from one value to the next, because a value of
  weight `w` adds at most `w b` and `w` is at most the remaining weight.
* The arithmetic floor: a bound under the rounding slack of the source dtype and of float arithmetic is raised to it,
  which the induction does not cover. When some accumulated error then ends above `tau_p`, the sweep is run again with the
  budget `tau_p - floor W_max`: with bounds raised to the floor, `|e_k| <= budget + floor (weight visited)`, so it ends
  within `tau_p`. When that budget is not positive, `tau` is too close to the arithmetic guards for this method and
  `ValueError` says which `tau` would do. The decoder does not change.

What differs from the paper:

* The accumulated error enters by its absolute value. The printed formula is signed, and with a signed error a region can
  end at three times its tolerance.
* Weights: the paper states unit weights; here the error is the weighted sum and the count of remaining values is the
  remaining weight. A region is a block of the domain (or a leaf, or a given label), not a block of the compressor.
* A value that the budget drives below the arithmetic floor gets that floor, as described above; no value is stored
  losslessly.
* With `early_share` 2.0 the bound is doubled only for a value that weighs less than half of what remains. The authors'
  class doubles also when two values or one are left, where the budget would be spent or exceeded.
* The interpolation predictor of the authors' compressor and their entropy coder are not used. The levels are coded as
  one sequence without context, as the authors do.

`early_share` 1.0 is the paper's rule. On 77 validation fields at three bounds 2.0 never wrote more bits and wrote fewer in 205
of the 231 pairs ([section 8.1](certified_recovery_theory.md#81-payload-over-plain-lorenzo-release-001004) of the theory page). A
finer `level_base` changed little there: on 24 of those fields 2 wrote the fewest bits, or as many as the best, in 61 of 72 pairs
against $`2^{0.5}`$ and $`2^{0.25}`$, and in nine of the other eleven at most 1.0 percent more. On two fields of the turbulent
radiative layer at 1e-2 it wrote 3.5 and 13.6 percent more ([the payloads](data/running_budget_settings_0_01_004.csv)).
Compare both on your data.

### `restore`

Where the running budget bounds each value as it goes, this one checks afterwards: QPET,
arXiv:2412.02799, PVLDB 18(8):2440-2453, Section 5.4, doi:10.14778/3742728.3742739. The base codec runs
at `eps_b`; then in every region whose integral is out of `tau_p` the source values are stored exactly, one by one, those
that contribute most to the excess first, until it is inside. The values go to the stream `restored`, with the layout of
the escape coder (delta-coded indices, then the raw source values).

* Parameters: `base` (default `lorenzo`) and `base_params`; `tighten`: `"auto"` (default) tries `eps_b = eps' / 2**g`
  for g = 0 to 8 in steps of 1/2, and further when `tau` is small, up to the first g with `eps_b <= tau_p / W_max` (there no
  region needs a stored value), and keeps the fewest payload bits, a tie keeping the smaller g; a number g (0 to 52)
  fixes it. The header records g. The size is a jagged function of the bound, because which regions fall out of
  tolerance changes with it, so the search takes half steps. A value the base already holds exactly, an escape among them, is never stored again.

What differs from the paper:

* QPET derives per-value bounds from the tolerance, among them a statistical bound for regions (Theorem 5.4) that it
  states is not strict, and tunes a global bound by sampling. Neither is used: the base runs at one bound,
  `eps' / 2**g`, chosen by encoding.
* The values of a region are stored in the order of their contribution to the excess, not in the order of their index.
* The predictor, the entropy coder and the search are ours.

The rate of `restore` depends strongly on where the values fall on the base's quantizer grid: a small change of
`eps_b` can move it by tens of percent, and the 2**-g steps do not explore that.

## Writing a codec

Subclass `teselado.codecs.Codec`, set `id`, implement `_validate_params`, `_encode` and `_decode`, and decorate the class with
`register`. The base class supplies the checks, the escapes, the header and the domain check. A trainable patch codec mixes in
`TrainableMixin` (`teselado.codecs.residual`), which defines the canonical state file and `state_sha256`. The tests in
`tests/codecs/` (for example `test_headers.py`, which validates every codec's header on every domain kind it supports)
show the checks an existing codec passes.
