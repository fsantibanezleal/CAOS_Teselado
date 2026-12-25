# Architecture

`teselado` turns a field defined on a domain (a grid, a latitude-longitude grid, a 2D triangle mesh or a point cloud)
into a description: a self-describing byte string that decodes to values within a bound `eps` chosen by the user of every
source value, and, for the certified codecs, keeps the weighted integral of every region within a tolerance `tau`. This
page describes how the package is divided, what each part depends on, how a codec is found and run, and the rules that
keep encoder and decoder in agreement.

![Modules and extras](svg/architecture.svg)

![Encode, verify, container, decode, project](svg/pipeline.svg)

## Modules

The package is `teselado/`. The core imports only `numpy` and `constriction` (the continuous integration job
`core-deps` of `.github/workflows/ci.yml` asserts that the declared runtime requirements are exactly those two).

| Module | Role | Needs |
|---|---|---|
| `teselado.domain` | `Domain`: frozen description of where the values live; quadrature weights; content hash | core |
| `teselado.tree` | Morton keys, `RegionTree` (binary, quad or octree over a grid), `KdTree` (median-split tree over meshes and point clouds), `point_order` | core |
| `teselado.quantize` | `dual_quantize`, `dequantize`, `verify_bound`, `lloyd` (generalised Lloyd with codebook splitting) | core |
| `teselado.entropy` | Static-model ANS coding of integer symbols (`encode_ints`, `decode_ints`), varints, empirical entropy | core (`constriction`) |
| `teselado.description` | The container (`Description`, `StreamSpec`, `make_description`), the header schema and its validation | core |
| `teselado.metrics` | Pointwise, relative L2, PSNR, spectral and region-integral metrics, all in float64 | core |
| `teselado.codecs` | The codec protocol (`Codec`), the registry (`register`, `get`, `available`), the escape coder, the shared residual step, the built-in codecs | core, or an extra (below) |
| `teselado.certify` | `CertifiedCodec`: the certified conservative recovery (offsets or projection), `project`, `feasible`, `regions_for`, `recovery_inputs` | core |
| `teselado.offsets` | The offsets of the quantizer that hold one integral a region: their count, the region errors, the choice and the `offsets` stream | core |
| `teselado.residual_coding` | The residual integers coded plain, differenced or in entropy classes named on a pruned tree, and `class_map` | core |
| `teselado.conserve_baselines` | `lsq-projection`, `tightened-bound`, `running-budget` and `restore`, the constraint baselines the certified recovery is measured against, and `offset-grid`, the offsets with no tolerance | core |
| `teselado.tessellate` | Candidate trees, the stream cost model, optimal tree pruning, the tree flag stream and the bound grid | core (torch-free) |
| `teselado.learned` | The learned tokenizers, the tessellation codec, the full `tesela` codec, training, checkpoints and the torch decoder platform | extra `learned` |
| `teselado.training_abi` | The training fingerprint of each codec ([training.md](training.md)) | core (torch-free) |

`import teselado` and `import teselado.codecs` never import torch (the test `tests/learned/test_core_imports.py` checks it
in a subprocess). `import teselado.learned` raises an `ImportError` that names the install command when the extra is
missing.

## Extras

Defined in `pyproject.toml`:

| Extra | Contents | What it enables |
|---|---|---|
| (none) | `numpy>=1.26`, `constriction>=0.4` | Domains, trees, quantizer, entropy coder, container, metrics, `lorenzo`, `patch-pca`, `shape-gain-vq`, `legendre`, `certified`, `lsq-projection`, `tightened-bound`, `running-budget`, `restore`, `offset-grid`, the torch-free tessellation code |
| `codecs` | `pysz>=1.1`, `zfpy>=1.0`, `hdf5plugin>=5`, `h5py>=3.10`, `zstandard>=0.22` | `zstd`, `sz3`, `zfp`, `sperr`. A missing library raises `ImportError` naming `pip install teselado[codecs]` when the codec is constructed, not at import |
| `learned` | `torch>=2.4`, `vector-quantize-pytorch>=1.34.1`, `einops>=0.8` | `vqvae`, `fsq`, `rfsq`, `ae-predictor`, `set-field`, `tessellation`, `tesela`, `fit`, checkpoints, `backend="torch"` of the certified decode |
| `dev` | `pytest`, `ruff`, `jsonschema`, `build`, `scipy` | The test suite and lint |

Python 3.11 or newer: the `zfpy` binding publishes wheels from Python 3.11 only, and Python 3.10 reached its end of life in
October 2026 (`CHANGELOG.md`, Changed).

## The registry

`teselado.codecs.base` holds a dictionary from codec id to class. `register` (usable as a decorator) adds a class under its
`id` and refuses a second class with the same id; `get(codec_id, **params)` returns an instance; `available()` returns the
sorted ids. Importing `teselado.codecs` registers the core codecs and, because it imports `teselado.certify`, the
conserving codecs `certified`, `lsq-projection`, `tightened-bound`, `running-budget` and `restore` and the reference
`offset-grid`. Importing `teselado.learned` registers the learned ones. The full list is in [codecs.md](codecs.md).

A codec class defines `id`, `_validate_params`, `_encode` (the streams of its main payload) and `_decode` (the field from
those streams). The base class `Codec` owns everything else:

1. `check_input` validates the field against its domain and `eps` (dtype float32 or float64, the domain shape, only finite
   values, `eps` finite and positive; the first bad index is named).
2. `_encode` produces the streams.
3. **Verify and escape.** The base class decodes the fresh streams in the same process and `verify_bound` lists every value
   with `|x - x_hat| > eps`. Those values are stored exactly in an `escapes` stream (`EscapeCoder`: delta-coded indices with
   ANS, then the source values as raw little-endian numbers). The guarantee is verified on the encoding machine, not
   assumed from the algorithm.
4. `make_description` writes the header (codec id and parameters, domain, value range, bound, conservation, streams with
   offsets, byte counts, counts and CRC-32, progressive prefixes, `payload_bits`).
5. `decode` checks the codec id and the domain hash against the header, validates the parameters again from the header, runs
   `_decode`, and applies the escapes.

A codec that does not certify conservation (`supports_conservation = False`, the default) raises `ValueError` when
`conservation` is given, so a header never claims a guarantee nothing checked.

## Domains and regions

A `Domain` (frozen) is one of `grid` (1 to 3 axes, spacing), `latlon` (two uniform coordinate vectors in degrees),
`mesh2d` (points and triangles) or `pointcloud` (2 or 3 coordinates, optional weights). Values are one per point in a
canonical order (C order for grids and latitude-longitude grids, node order otherwise). `weights()` gives the quadrature
weights in float64: the cell volume on a grid, `cos(lat) dlat dlon` on a latitude-longitude grid, a third of the area of
every incident triangle on a mesh (lumped area), the given weights or `1/n` on a point cloud. `sha256()` hashes kind,
shape, spacing, coordinates (float64 little endian), connectivity (int64) and, for point clouds, the given weights or the
marker `uniform`; derived weights are not hashed, so the hash does not depend on a platform's `libm`. The hash goes into
every header and a decode on another domain is refused.

Regions (the sets whose integrals the certified codecs keep) come from `certify.regions_for`: blocks of `block` cells per
axis on a grid or latitude-longitude grid, the leaves of a `KdTree` with `leaf_size = block * block` on a mesh or point
cloud, or labels given by the caller.

## Decoder platforms

The certified recovery separates what a decoder must reproduce bit for bit from what it may compute on any platform.

* The **base reconstruction** `v0` comes from the base codec's decode. A codec with `bit_exact_decode = True` (the Lorenzo
  codec: integer arithmetic only) reproduces it exactly everywhere. A learned codec has `bit_exact_decode = False`
  (equality across machines is measured, not proven); what it reproduces elsewhere is set by its
  `decoder_precision`, below.
* Under the **offsets**, the default of a base with a residual grid, a decoder computes `p + (s q + o)` in float64 from the
  prediction `p`, the codes `q` and the offset `o` of the region and casts once. There is no solver and nothing to tolerate
  beyond `delta`; the `torch` backend gives the same values. Statement and proof:
  [certified_recovery_theory.md](certified_recovery_theory.md).
* The **projection** is computed from `v0`, the weights, the targets and the box. `certify.project` is the numpy reference
  (float64). `teselado.learned.project.project_torch` computes the same projection in float64 with torch on `"cpu"` or
  `"cuda"`, selected with `CertifiedCodec.decode(..., backend="torch", device="cuda")`. `device` moves the projection
  only; the network of a learned base moves with `base_device` (below), and the refinement and the targets stay on the
  CPU. A missing torch or device is an error, never a silent fall back to numpy. The pointwise bound holds whatever multiplier a platform computes (see
  [certified_recovery_theory.md](certified_recovery_theory.md)).
* Parity of the projection: torch on CPU matches numpy to 1e-12 of the range on every test field
  (`tests/learned/test_project_torch.py`, `test_torch_cpu_matches_numpy`); CUDA matches within the decoder tolerance `delta`
  (`test_torch_cuda_matches_numpy_within_delta`, which needs a GPU); the bound and the integrals hold on both
  (`test_decode_backend_torch_keeps_bound_and_integrals`).
* **Learned codecs, double precision (the default).** `decoder_precision="double"` runs the network from the symbols to
  the prediction in float64 and records that in the description. It is for decoding elsewhere: the rounding of float64 is
  far below the decoder tolerance `delta` (at most 1e-6 of the range), so that the bound and the region integrals of a
  learned base hold where another processor or a graphics card runs the decode. The encoder's own passes, which choose
  the symbols, stay in float32: the symbols are transmitted, so they need no agreement between machines.
* **Descriptions of earlier releases and `decoder_precision="single"`.** A header without the key was written in float32
  and is read so, whatever the reading instance was made with. Another processor then rounds the network differently: the
  values move by up to 1.2e-5 of the value range and exceed the bound by up to 2.6 % on trained models
  ([issue 53](https://github.com/fsantibanezleal/CAOS_Teselado/issues/53)), which is above `delta`: the bound of such a
  description holds on the machine and library versions that wrote it, and the guarantee across platforms covers the
  recovery (offsets or projection) given the base reconstruction.
* **Device.** `LearnedCodec.decode` and `decode_prefix` take `device` (`"cpu"`, default, or `"cuda"`) for the network of
  a description in double precision; the wrappers' `decode` takes `base_device` and passes it to a learned base. A
  description in single precision on `"cuda"` raises `ValueError`, as does a missing device. Deterministic mode is not
  asked of CUDA, and no global torch setting is left changed.

### What a decode moves between platforms, measured

226 descriptions of 52 trained models of the product, written on a processor with AVX2, were decoded by a second process
restricted to SSE4 instructions and, in double precision, on a graphics card (GeForce RTX 4070 Laptop, CUDA 13.2, torch
2.16.0). They cover seven two-dimensional cases, two held-out validation fields of each (one on the mesh of 179,000
nodes), at 1e-2 and 1e-4 of the value range; `set-field` stands for three models per case, of different patch or token
sizes. A description is beyond the bound when any value departs from the source field by more than `eps`; the move is the
largest difference from the encoder's own decode.

| Codec | Descriptions | Beyond the bound: single, SSE4 | double, SSE4 | double, card | Largest move over the range: single, SSE4 | double, SSE4 | double, card |
|---|---|---|---|---|---|---|---|
| `ae-predictor` | 24 | 0 | 0 | 0 | 4.4e-07 | 0 | 0 |
| `vqvae` | 24 | 10 | 0 | 0 | 6.8e-07 | 7.4e-16 | 3.0e-10 |
| `fsq` | 24 | 9 | 0 | 0 | 7.7e-07 | 5.9e-16 | 7.6e-11 |
| `rfsq` | 24 | 10 | 0 | 0 | 7.9e-07 | 4.4e-16 | 1.5e-10 |
| `set-field` | 78 | 33 | 0 | 0 | 1.2e-05 | 8.1e-16 | 6.2e-16 |
| `tessellation` | 26 | 0 | 0 | 0 | 3.4e-06 | 4.2e-16 | 3.1e-16 |
| `tesela` | 26 | 0 | 0 | 0 | 3.6e-06 | 4.2e-16 | 3.1e-16 |

In single precision 164 of the 226 descriptions change and 62 end beyond their bound, by up to 2.6 %; the largest move
is above the decoder tolerance `delta` (at most 1e-6 of the range). In double precision every description stays inside its
bound on both platforms. The predictions differ by about 1e-15 of the range, which is what the case stored in float64 (the
lid-driven cavity) shows directly. A value stored in float32 changes only when its prediction lies at the boundary between
two float32 numbers: of the 5,404,982 values of the other six cases, 1 changes on the SSE4 processor and 18 on the card,
by 3.0e-10 of the range at most. The region integrals of the 26 `tesela` descriptions stay within 0.986 of `tau` on
every platform. The payload hardly depends on the precision: the ratio of double to single is 1.000 in the median and
between 0.997 and 1.011.

Every row is in [data/decoder_precision_0_01_005.csv](data/decoder_precision_0_01_005.csv). The measurement says what these
platforms do; it does not prove equality on every platform, which is why learned codecs keep `bit_exact_decode = False`.

## Determinism rules

* The canonical header (sorted keys, compact separators, UTF-8) and the stream order make a description a pure function of
  the field, the domain, the parameters and (for learned codecs) the state.
* Encoding twice, also in fresh processes and under different `PYTHONHASHSEED` and thread counts, gives identical bytes for
  the core codecs and the certified codec (tests `test_determinism_*`).
* Every network forward pass inside `encode` and `decode` on the CPU runs under `deterministic_cpu`: no gradients,
  deterministic algorithms, one intra-op thread. The encoder's symbol choice is float32; the passes from the symbols to
  the prediction are float64, or float32 for descriptions written in single precision. The encoder verifies the bound
  with the very decode its header names.
* A byte or state hash of a learned codec is reproducible on the machine and library versions that made it, not across
  machines: torch rounds differently across platforms, and a pinned hash recorded on Windows failed on the Linux runners
  ([pull request 8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8)). The tests that pin such a hash carry a platform key
  `(sys.platform, platform.machine(), torch.__version__)` and skip elsewhere.
* The torch thread count enters the pinned hashes: the learned tests set 2 threads (`tests/learned/conftest.py`). The
  fitted state of `patch-pca` comes from LAPACK's SVD, whose last bit moves with the number of BLAS threads (1.1e-16 of a
  unit vector, measured with 1 to 16 threads): fit it once and distribute the state.
* The Legendre codec orthonormalizes its basis by modified Gram-Schmidt run twice in a fixed column order (not LAPACK QR),
  so the signs of the columns are fixed by construction and the encoder and the decoder agree on any platform.
* Domain hashes cover stored data only, never a value derived through the platform's math library.
* The header is sealed by its own `crc32` (contract 1.2.0), so the same input gives the same header bytes; a description
  written before 1.2.0 has no such property and is read as before.

## Failure behaviour

Corruption and misuse raise, they do not decode silently.

* `DescriptionError` (a `ValueError`) names the failed check of the container: bad magic, truncated header or streams,
  non-canonical header, schema violation, non-contiguous offsets, a `payload_bits` that is not eight times the stream bytes,
  a prefix rule, a failed CRC-32, trailing bytes, a codec or domain mismatch.
* Both parts are protected. Each stream carries a CRC-32 since contract 1.1.0, and the header carries one of its own
  canonical JSON since contract 1.2.0, so an altered parameter (an offset count, a bound) is refused by `from_bytes` and by
  every decoder before anything of it is used. A description written before has no header `crc32` (and before 1.1.0 none
  per stream): its header is read as it stands.
* An offsets count above 65536 is refused, and the offsets decoder computes only the offsets its stream names, so no
  header makes it allocate a table.
* Before the contract carried a checksum, a bit flip inside a stream body was caught only when it broke the ANS state:
  300 random single-bit flips in the streams of a 64 x 64 Lorenzo description raised in 283 cases and decoded silently to a
  wrong field in 17 ([pull request 1](https://github.com/fsantibanezleal/CAOS_Teselado/pull/1)). Contract 1.1.0 adds a
  CRC-32 per stream and refuses all 300 (`tests/core/test_description.py`,
  `test_every_single_bit_flip_in_the_streams_of_a_real_description_is_detected`).
* `NotApplicableError` (a `ValueError`) reports that a codec cannot run on a domain kind or shape, with the reason; the
  product records the cell as not applicable instead of a failure.
* The certified encoder decodes in the same process and checks the bound and every integral before returning; a failure
  raises `RuntimeError` naming the value or the region.

Sources of the numbers on this page: `tests/learned/test_project_torch.py`, `tests/learned/conftest.py`,
`tests/core/test_description.py`, pull requests [1](https://github.com/fsantibanezleal/CAOS_Teselado/pull/1) and
[8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8).
