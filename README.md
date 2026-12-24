# teselado

**Error-bounded discrete descriptions of physical fields: a pointwise bound you choose, the integral of every region kept to a stated tolerance, on grids, spheres, meshes and point clouds.**

[![CI](https://github.com/fsantibanezleal/CAOS_Teselado/actions/workflows/ci.yml/badge.svg)](https://github.com/fsantibanezleal/CAOS_Teselado/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/fsantibanezleal/CAOS_Teselado)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/teselado)](https://pypi.org/project/teselado/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25512156.svg)](https://doi.org/10.5281/zenodo.25512156)

`teselado` is the engine of [Tesela](https://github.com/fsantibanezleal/CAOS_Tesela). It cuts a field into patches, describes
each patch with a few discrete symbols plus a correction, and recovers the field from that description with two guarantees
that hold on every decoder platform the product measures: every recovered value is within `eps` of the source, and the
weighted integral of every region is within `tau` of the source's. Release 0.01.003 is on PyPI as `teselado` 0.1.3.

---

## Part 1. Vision

### 2. Motivation and problem

Simulation and reanalysis archives grow by hundreds of terabytes a day, and the people who keep them cannot store, move or
trust everything they produce. A reduced copy is useful only when its users can check what it keeps. Three families of
reduction each leave a gap:

* **error-bounded compressors** (SZ3, ZFP, SPERR and their relatives) state a pointwise bound but not what happens to the
  budgets of the field, such as the mass in a patch; a raw-data bound alone failed to keep a derived density within
  tolerance in a published study;
* **learned tokenizers and neural compressors** give compact discrete codes, but take no error-bound target and carry no
  guaranteed maximum error;
* **the published ways to keep integrals** either project the decoded field (which loses the pointwise bound) or tighten
  the pointwise bound until the integrals follow (which costs a large rate).

![One region: values move inside their boxes to meet the integral](docs/svg/certified_projection.svg)

The figure is the central idea: the base reconstruction `v0` of a region is within `eps_q` of the source, and the decoder moves
every value by a clipped shift inside a box of half-width `b`, so the pointwise bound holds whatever the shift is, while the
shift is chosen so that the weighted sum over the region meets its stored target.

### 3. KPIs: impact and value

The value of a reduced copy is read in the size of the archive it replaces and in what the user can still check. The figures
below describe the problem (they are not results of this package); the package's own results are measured per case by the
product's benchmark.

| Indicator | Figure | Source |
|---|---|---|
| Archive growth of one weather centre | about 480 terabytes added each day (March 2026) | [ECMWF, the living archive](https://www.ecmwf.int/node/31124) |
| Climate model output downloaded | 41 petabytes by January 2025, from more than 16 petabytes of distinct data (about 28 petabytes with replicas) | [CMIP6 data usage, GMD 19, 2026](https://gmd.copernicus.org/articles/19/8977/2026/gmd-19-8977-2026.html) |
| Forecast production of one centre | 360 terabytes a day, planned above one petabyte a day by 2027 | [ECMWF Newsletter 184](https://www.ecmwf.int/node/29462) |
| Reduction that kept the information | 17 times smaller than double precision keeping 99 percent of the real information of one atmospheric dataset | [Klöwer et al. 2021](https://doi.org/10.1038/s43588-021-00156-2) |

What the guarantees buy, by role: simulation teams can save more time steps and members for the same storage and know what
each copy keeps; archive managers get smaller copies with a stated fidelity anyone can check; data stewards publish
descriptions whose bound and tolerances travel in the header; machine-learning teams get compact inputs whose error is known
for every value. The cost of keeping the budgets exact is not assumed: it is the rate overhead of the certified recovery,
measured on each dataset (section 11).

### 4. Solution overview

A field on a grid, a latitude-longitude grid, a 2D triangle mesh or a point cloud becomes a short, self-describing byte
string, a **description**: a tessellation of the domain into patches, a few discrete symbols per patch, side information and
an error-bounded residual. The decoder rebuilds the field within `eps` of the source at every value. Every codec checks the
bound itself (it decodes inside `encode`) and stores any value it could not hold exactly, so the guarantee is verified, not
assumed. The `certified` codec wraps any error-bounded codec and additionally keeps the weighted integral of every region
within `tau`; the `tessellation` codec chooses the tiling and the number of symbol levels per patch from the actual coded
bits and records a certified bound for every prefix of its symbols, so a truncated description decodes with its own error
bars; the `tesela` codec is the two together.

### 5 and 6. Screenshot and demo

This repository is the engine and ships no user interface. The product's web companion, with the benchmark, the interactive
views of descriptions and the notebooks, is the product's live site: https://tesela.fasl-work.com. No screenshot is embedded
here.

---

## Part 2. Technical overview

### 7. How the problem is modeled

A field $u \in \mathbb{R}^N$ is sampled at points $x_i$ of a domain with quadrature weights $w_i > 0$ (cell volumes,
$\cos(\text{lat})\,d\text{lat}\,d\text{lon}$, lumped triangle areas). A partition $P_1,\dots,P_R$ gives each region the weight
$W_k = \sum_{i\in P_k} w_i$. A description $D$ is decoded to $\hat u = R(D)$ and must satisfy, for a user-chosen $\varepsilon$ and
$\tau$,

$$|\hat u_i - u_i| \le \varepsilon\ \ \forall i, \qquad \Big|\sum_{i\in P_k} w_i\,(\hat u_i - u_i)\Big| \le \tau\ \ \forall k. \tag{1}$$

The first is the pointwise bound; the second keeps the budget of every region (mass, energy) and, summed, of the domain.

**Error-bounded coding.** Every codec ends with the same step: the decoder reproduces a prediction $p$ from what the
description holds, and the residual is coded by dual quantization at the bound,
$$q_i = \operatorname{rint}\!\Big(\frac{u_i - p_i}{2\varepsilon}\Big),\qquad \hat u_i = p_i + 2\varepsilon\, q_i,\qquad |\hat u_i - u_i| \le \varepsilon, \tag{2}$$
with $q$ entropy coded by a static-model asymmetric numeral system. Whatever float rounding leaves outside $\varepsilon$ goes to an
`escapes` stream, found by decoding in the encoder.

**Certified recovery.** The base codec runs at $\varepsilon_q = \varepsilon - b - \delta - s$ ($b = \beta\varepsilon$ the box, $\delta$ the
decoder tolerance, $s$ arithmetic slack). The encoder stores the region integrals quantized with step $2\tau'$. The decoder
computes $r_k = \hat m_k - \sum_{i\in P_k} w_i v^0_i$ and outputs
$$v_i = v^0_i + \operatorname{clip}(\lambda_k, -b_i, b_i),\qquad \sum_{i\in P_k} w_i \operatorname{clip}(\lambda_k,-b_i,b_i) = r_k. \tag{3}$$
Since the clip bounds every shift by $b$, $|v_i - u_i| \le b + \delta + \varepsilon_q \le \varepsilon$ for any multiplier a platform computes;
the integrals hold whenever the region is feasible, which the encoder ensures by refining the values of an infeasible region.
Proof, solvers and the mean anchor: [docs/certified_recovery_theory.md](docs/certified_recovery_theory.md).

**Tessellation by coded bits.** The optimal cost of a node of the candidate tree is
$$J^*(n) = \chi(n) + \min\Big(\min_{l} J_{\rm leaf}(n,l),\ \sum_{c\in\text{children}(n)} J^*(c)\Big), \tag{4}$$
where $J_{\rm leaf}(n,l)$ is the number of bits to code node $n$ as one patch with $l$ residual quantizers (symbols plus
residual) and $\chi(n)$ is the one flag of a decision node. A bottom-up pass gives the tessellation of minimum total cost;
each patch and prefix stores a bound $B(j) = \varepsilon\,2^{j/8}$ at least as large as the error of that prefix. Details:
[docs/tessellation_theory.md](docs/tessellation_theory.md).

### 8. Architecture

![Modules and extras](docs/svg/architecture.svg)

The core needs numpy and constriction only; established compressors (`codecs`) and the learned codecs and torch decoder
platform (`learned`) are extras that register their codecs when imported. See [docs/architecture.md](docs/architecture.md).

### 9. Pipeline

![Encode, verify, container, decode, project](docs/svg/pipeline.svg)

### 10. Features

* Four domain kinds with quadrature weights and a content hash: grid (1 to 3 axes), latitude-longitude grid, 2D triangle
  mesh, point cloud.
* A registry of codecs behind one protocol: the Lorenzo predictor, zstd, SZ3, ZFP and SPERR wrappers, three patch
  codecs (principal components, shape-gain codebook, Legendre polynomials), five learned tokenizers, the bound-targeted
  tessellation and three conserving codecs (see [docs/codecs.md](docs/codecs.md)).
* A pointwise bound verified inside `encode` for every codec, with exact storage of any value a codec could not hold.
* The certified conservative recovery: a pointwise bound and every region integral at once, on any error-bounded base codec,
  with value-level refinement, an automatic box share, a mean-anchored base and region grid offsets.
* Decoder platforms of the certified projection: numpy reference, torch on CPU and CUDA in float64.
* Bound-targeted tessellation by optimal tree pruning on the estimated coded bits, with a guard that also codes every fixed
  tree of the patch range and keeps the fewest payload bits, certified bounds per patch and prefix and truncatable
  descriptions.
* A self-describing container with a JSON schema, canonical header, a CRC-32 per stream and strict checks on read
  ([docs/container.md](docs/container.md)).
* Static-model ANS entropy coding of integer streams through `constriction`.
* Training with a record (validation curve, patch-mean reference, timings), per-field domains, checkpoints verified by
  hash and a training fingerprint per codec ([docs/training.md](docs/training.md)).
* Error, spectral and region-integral metrics in float64; a codec registry for new codecs.
* The core imports no torch; extras are optional and fail with the install command.

### 11. Metrics and status

Status: release 0.01.003 (PyPI version 0.1.3, the same release without the zero padding), development status alpha.
Every release is archived on Zenodo under the concept DOI [10.5281/zenodo.25512156](https://doi.org/10.5281/zenodo.25512156)
(release 0.01.000: [10.5281/zenodo.25512157](https://doi.org/10.5281/zenodo.25512157); each later release gets its own version DOI under the concept DOI). Python 3.11 or newer; core dependencies
`numpy>=1.26` and `constriction>=0.4`. Continuous integration runs the tests on Python 3.11 and 3.13 and checks that the core
declares exactly those two requirements.

Measured with release 0.01.003 unless the row says otherwise. Each source is a test of this repository, a pull request or a
page with the command that reproduces the figure.

| Quantity | Value | Source |
|---|---|---|
| Rate of `certified` over plain Lorenzo, 256 x 256 synthetic power-law field (slope -3), 16 x 16 blocks, eps 1e-3 of the range, tau 0.01 eps W, `beta="auto"` | 1.0189 (199928 against 196216 payload bits) | [test_certified.py](https://github.com/fsantibanezleal/CAOS_Teselado/blob/main/tests/certify/test_certified.py), `test_rate_overhead_is_recorded_and_bounded` |
| The same ratio, median over 12 held-out fields of a turbulent radiative layer case (The Well, 128 x 384), eps 1e-2, 1e-3, 1e-4 of the range (release 0.01.002) | 1.073, 1.044, 1.027 | [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23) |
| Largest error over eps and largest integral error over tau on those fields (release 0.01.002) | 0.9984 and 0.9889 | [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23) |
| Certified over measured prefix bound of the tessellation, 37 x 34 synthetic fields, tiny network, every patch at three quantizers | median 1.037, maximum 1.090 | [test_tessellation.py](https://github.com/fsantibanezleal/CAOS_Teselado/blob/main/tests/learned/test_tessellation.py), `test_prefix_bounds_hold_and_are_tight` |
| Estimated over actual coded bits of the pruned tessellation, 128 x 384 synthetic field, eps 1e-3 of the range, 300 CPU training steps | 0.974 | [command](https://github.com/fsantibanezleal/CAOS_Teselado/blob/main/docs/tessellation_theory.md), section 9 |
| `set-field` validation relative L2 over that of the patch means alone, 3,000 steps (not a finished training) | PDEBench diffusion-reaction, patch 16: 0.824, 0.777, 0.686 (seeds 0, 1, 2); PDEBench shallow water, patch 8: 0.348; AirfRANS pressure, leaf 256: 0.840 | [pull request 30](https://github.com/fsantibanezleal/CAOS_Teselado/pull/30) |
| Encode time of `tesela` with default parameters, 128 x 384 synthetic field, untrained network, CPU (i9-14900HX, 8 torch threads, machine shared with other work) | 42 to 55 s over two runs; 21 to 34 s with `tree_guard=False` on the base; 3.2 to 4.4 s with `beta=0.05`, `anchor="none"` | [learned_cases.py](https://github.com/fsantibanezleal/CAOS_Teselado/blob/main/tests/learned/learned_cases.py) and the [command](https://github.com/fsantibanezleal/CAOS_Teselado/blob/main/docs/tessellation_theory.md), section 9 |

The overhead of the certified recovery depends on the field and is larger on fields that are mostly a near-constant background;
the product's benchmark reports it per case.

---

## Part 3. Getting started

### 12. Quick start

```bash
pip install teselado                  # core
pip install "teselado[codecs]"        # + zstd, sz3, zfp, sperr
pip install "teselado[learned]"       # + learned codecs and the torch decoder platform
```

```python
import numpy as np
from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain

x = np.cumsum(np.random.default_rng(0).normal(size=(384, 128)), axis=0).astype("float32")
domain, codec = Domain.grid(x.shape), get("lorenzo")
eps = 1e-3 * float(x.max() - x.min())
blob = codec.encode(x, domain, eps).to_bytes()               # the container bytes
y = codec.decode(Description.from_bytes(blob), domain)       # decoded on the same domain (hash checked)
assert np.abs(y.astype("float64") - x).max() <= eps          # the pointwise bound holds
print(len(blob), Description.from_bytes(blob).bpv)           # bytes and payload bits per value
```

The same field with the integral of every 16 x 16 region kept within `tau`:

```python
import numpy as np
from teselado.certify import regions_for
from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain
from teselado.metrics import integral_error_over_tau, max_err_over_eps

x = 5.0 + np.cumsum(np.random.default_rng(0).normal(size=(128, 128)), axis=0).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-3 * float(x.max() - x.min())
tau = 0.01 * eps * 16 * 16                                   # a tolerance on the integral of a 16 x 16 region
codec = get("certified")                                      # base lorenzo, beta and anchor chosen by the encoder
d = Description.from_bytes(codec.encode(x, domain, eps, tau=tau).to_bytes())
y = codec.decode(d, domain)
labels, n = regions_for(domain, "blocks", 16)
print(max_err_over_eps(x, y, eps), integral_error_over_tau(x, y, domain.weights(), labels, n, tau))  # both at most 1.0
```

A learned codec, with the `learned` extra (a freshly initialised network holds the bound at an untrained rate; see
[docs/training.md](docs/training.md) to train it):

```python
import numpy as np
import teselado.learned
from teselado.codecs import get
from teselado.domain import Domain

yy, xx = np.mgrid[0:32, 0:32] / 32.0
x = (np.sin(7 * xx) + np.tanh((yy - 0.5) / 0.05)).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-2 * float(x.max() - x.min())
codec = get("set-field", patch=8, width=16, siren_width=16).init_untrained(float(x.min()), float(x.max()))
d = codec.encode(x, domain, eps)
print(d.bpv, float(np.abs(codec.decode(d, domain).astype("float64") - x).max() / eps))   # second value at most 1.0
```

The full walk-through, with every family and troubleshooting, is [docs/user_guide.md](docs/user_guide.md).

### 13. Project structure

```
teselado/
  domain.py            Domain: grid, latlon, mesh2d, pointcloud; weights; content hash
  tree.py              Morton keys, RegionTree, KdTree, point_order
  quantize.py          dual quantization, bound verification, generalised Lloyd
  entropy.py           static-model ANS coding of integer symbols
  description.py       the container, StreamSpec, header schema and checks
  metrics.py           error, spectral and region-integral metrics
  certify.py           certified conservative recovery and its projection solvers
  conserve_baselines.py  lsq-projection and tightened-bound
  training_abi.py      the training fingerprint per codec
  tessellate.py        candidate trees, cost model, optimal pruning, tree flags
  codecs/              base (protocol, registry, escapes), lorenzo, external, pod, shapegain, legendre, residual
  learned/             tokenizers, set-field, tessellation and tesela, training, checkpoints, torch projection
  schemas/             description.schema.json (contract description 1.1.0)
docs/                  architecture, theory, codecs, container, training, user guide, history, references; svg/
tests/                 core, codecs, certify, tessellate, learned
.github/workflows/     ci.yml, publish.yml
```

### 14. API

| Function or class | Module | What it does |
|---|---|---|
| `Domain` | `teselado.domain` | The support of a field: `grid`, `latlon`, `mesh2d`, `pointcloud`; `weights()`, `points()`, `sha256()` |
| `morton_encode`, `morton_decode` | `teselado.tree` | Morton keys of integer coordinates and back |
| `RegionTree`, `KdTree`, `point_order` | `teselado.tree` | Quad or octree over a grid, median-split tree over points, the canonical scan order |
| `dual_quantize`, `dequantize`, `verify_bound` | `teselado.quantize` | Integer codes at step $2\varepsilon$, back, and the indices that violate the bound |
| `lloyd` | `teselado.quantize` | Generalised Lloyd with codebook splitting |
| `encode_ints`, `decode_ints`, `empirical_entropy_bits`, `put_varint`, `get_varint` | `teselado.entropy` | Static-model ANS coding of integer symbols, entropy, varints |
| `Description`, `StreamSpec`, `DescriptionError`, `header_schema`, `make_header`, `make_description`, `MAGIC` | `teselado.description` | The container, its header schema and constructors |
| `max_abs_error`, `max_err_over_eps`, `rel_l2`, `psnr`, `radial_spectrum`, `log_spectral_distance`, `region_integrals`, `integral_error_over_tau` | `teselado.metrics` | Error, spectral and region-integral metrics |
| `Codec`, `EscapeCoder`, `register`, `get`, `available`, `check_input` | `teselado.codecs` (`codecs.base`) | The codec protocol, escapes, the registry, input validation |
| `NotApplicableError` | `teselado.codecs` | A codec cannot run on this domain; the message gives the reason |
| `LorenzoCodec` | `teselado.codecs.lorenzo` | `lorenzo` |
| `ZstdCodec`, `Sz3Codec`, `ZfpCodec`, `SperrCodec` | `teselado.codecs.external` | `zstd`, `sz3`, `zfp`, `sperr` |
| `PatchPcaCodec` | `teselado.codecs.pod` | `patch-pca` |
| `ShapeGainVqCodec` | `teselado.codecs.shapegain` | `shape-gain-vq` |
| `LegendreCodec` | `teselado.codecs.legendre` | `legendre` |
| `residual_codes`, `code_residual`, `decode_residual`, `patch_grid`, `extract_patches`, `assemble_patches`, `encode_means`, `decode_means`, `check_patch_param`, `TrainableMixin` | `teselado.codecs.residual` | The shared residual step, patch geometry, patch means and the trainable state |
| `CertifiedCodec`, `regions_for`, `project`, `feasible`, `recovery_inputs` | `teselado.certify` | The certified recovery, its regions, projection, feasibility test and the inputs of a browser decoder |
| `LsqProjectionCodec`, `TightenedBoundCodec` | `teselado.conserve_baselines` | The two constraint baselines |
| `bound_value`, `bound_index`, `CandidateTree`, `leaves_from_choices`, `tree_flags`, `encode_tree`, `decode_tree`, `StreamModel`, `NodeData`, `Models`, `mean_steps`, `models_all`, `models_leaves`, `leaf_cost_parts`, `leaf_costs`, `estimate_by_stream`, `Pruning`, `prune`, `OptimizeResult`, `optimize`, `ideal_bits`, `stream_table_bytes` | `teselado.tessellate` | Candidate trees, cost model, optimal pruning, tree flag stream, bound grid (torch-free) |
| `VqVaeCodec`, `FsqCodec`, `ResidualFsqCodec` | `teselado.learned.tokenizer` | `vqvae`, `fsq`, `rfsq` |
| `AePredictorCodec`, `BlockAutoencoder` | `teselado.learned.aepredictor` | `ae-predictor` and its autoencoder |
| `SetFieldCodec`, `SetFieldNet`, `Tessellation` | `teselado.learned.setfield` | `set-field`, its network and its fixed tessellation |
| `TessellationCodec`, `TeselaCodec`, `ResidualSetField`, `unit_coords`, `patch_scale`, `chunk_plan` | `teselado.learned.tessellation` | `tessellation`, `tesela` and their network helpers |
| `fit` | `teselado.learned.train` | Train a learned codec; returns the training record |
| `of`, `TRAINING_ABI`, `TRAINING_ABI_SINCE` | `teselado.training_abi` | The training fingerprint of each codec (no torch needed) |
| `save_checkpoint`, `load_checkpoint`, `Checkpoint`, `n_parameters` | `teselado.learned.checkpoint` | Checkpoints verified by size and hash |
| `LearnedCodec`, `DomainCache`, `parse_state`, `relative_l2` | `teselado.learned.base` | The base of the learned codecs, the structure cache, the state parser, the relative L2 |
| `project_torch`, `check_device` | `teselado.learned.project` | The certified projection on torch (CPU, CUDA) |
| `deterministic_cpu`, `pad_field`, `span_of`, `scale_in`, `scale_out`, `groups`, `ResBlock`, `Quantizer`, `GridAutoencoder`, `fourier_features`, `SetEncoder`, `FilmSiren` | `teselado.learned.nets` | Shared network parts and the deterministic CPU context |

### 16. Documentation

* [docs/architecture.md](docs/architecture.md): modules, extras, the registry, decoder platforms, determinism rules
* [docs/certified_recovery_theory.md](docs/certified_recovery_theory.md): the projection, the guarantee and its proof, the solvers
* [docs/tessellation_theory.md](docs/tessellation_theory.md): candidate trees, the cost, pruning, certified prefixes
* [docs/codecs.md](docs/codecs.md): every registered codec
* [docs/container.md](docs/container.md): the byte layout and the checks
* [docs/training.md](docs/training.md): `fit`, its record, checkpoints
* [docs/user_guide.md](docs/user_guide.md): install, examples per family, troubleshooting
* [docs/development_history.md](docs/development_history.md): what changed and why, newest first
* [docs/references.md](docs/references.md): the works the methods rest on
* [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), issues at
  https://github.com/fsantibanezleal/CAOS_Teselado/issues

### 17. References

1. Tao, Di, Chen and Cappello (2017). *Significantly Improving Lossy Compression for Scientific Data Sets Based on
   Multidimensional Prediction and Error-Controlled Quantization.* IEEE IPDPS 2017. arXiv:1706.03791.
2. Liang, Zhao, Di, Li, Underwood, Gok et al. (2022). *SZ3: A Modular Framework for Composing Prediction-Based
   Error-Bounded Lossy Compressors.* arXiv:2111.02925.
3. Mentzer, Minnen, Agustsson and Tschannen (2023). *Finite Scalar Quantization: VQ-VAE Made Simple.* arXiv:2309.15505.
4. Sullivan and Wiegand (1998). *Rate-Distortion Optimization for Video Compression.* IEEE Signal Processing Magazine
   15(6):74-90. DOI 10.1109/79.733497.
5. Bamler (2022). *Understanding Entropy Coding With Asymmetric Numeral Systems (ANS): a Statistician's Perspective.*
   arXiv:2201.01741.

The complete list, with short descriptions, is [docs/references.md](docs/references.md).

To cite `teselado`: Santibáñez-Leal, F. *teselado: error-bounded discrete descriptions of physical fields* (software).
Zenodo. https://doi.org/10.5281/zenodo.25512156 (the concept DOI, which resolves to the latest release).

MIT licensed.
