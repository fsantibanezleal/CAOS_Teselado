# Training

Two kinds of codec carry shared state that is fitted before use:

* the **patch codecs** `patch-pca` and `shape-gain-vq` (numpy, fitted with their own `fit` method);
* the **learned codecs** `vqvae`, `fsq`, `rfsq`, `ae-predictor`, `set-field`, `tessellation` and `tesela` (torch, trained
  with `teselado.learned.fit`).

The bound does not depend on the state: a state only changes the rate. A codec that needs a state and has none raises
`RuntimeError` ("call fit(...) or load_state(path) first"); `init_untrained` installs a freshly initialised network, which
still holds the bound (the residual carries everything) at the rate of an untrained predictor.

## The state file and its hash

The state of a codec is a canonical byte string: a magic, a JSON header (codec id, architecture parameters, the scale
`lo` and `hi`, the dtypes) and the arrays as raw little-endian float64 (the exact float32 values for a network), so
saving and loading are bit exact and the hash covers architecture, scale and weights. `state_sha256` is the SHA-256 of
those bytes. It is written into the `codec.params` of every header written with that state and checked at decode
(`DescriptionError`: "the description was written with state ... but the loaded state is ..."). `save_state(path)` and
`load_state(path)` read and write the file; `load_state` refuses a file of another codec, another architecture setting, a
network that does not fit, or bytes that are not in canonical form.

## `fit`

```python
from teselado.learned import fit

record = fit(codec, samples, domain, *, steps, batch=None, lr=2e-4, warmup=500, seed=0, device="cpu",
             val_samples=None, val_domains=None, eval_every=500, precision="fp32")
```

`codec.fit(samples, domain, **kwargs)` calls the same function. The patch codecs have their own
`fit(samples, domain, *, seed=0, max_patches=200_000)` which returns the codec.

| Argument | Meaning |
|---|---|
| `samples` | Any iterable of arrays in the domain's shape; memory-mapped records are fine. At least one field |
| `domain` | One `Domain`, or a sequence with one `Domain` per field (see below) |
| `steps` | Number of optimizer steps (positive integer) |
| `batch` | The codec's `default_batch` (16) when `None` |
| `lr`, `warmup` | AdamW learning rate (2e-4) and warm-up steps (500, clamped to half the steps); then cosine decay to zero |
| `seed` | Seeds `torch` and the random crops or patches; the run is deterministic for a seed |
| `device` | `"cpu"` or `"cuda"`; `"cuda"` without a CUDA torch raises `RuntimeError` |
| `val_samples`, `val_domains` | Validation fields and their domains |
| `eval_every` | Validation every this many steps (and at the last step) |
| `precision` | `"fp32"`, or `"bf16"` (autocast on CUDA only; `ValueError` on the CPU) |

**The loop.** Grids are cropped at random (64 x 64, or the whole field when smaller); `set-field` and `tessellation` draw
random patches of their tessellation. The loss is the mean squared error in the scaled units plus the quantizer's own terms
(the commitment loss of the `vqvae`); the `tessellation` loss is the sum over every prefix of its residual quantizers.
AdamW with weight decay 1e-4, gradient norm clipped at 1. A loss that is not finite raises `RuntimeError` naming the step.
Validation computes the relative L2 over whole validation fields,
$`\|\hat x - x\| / \|x - \bar x\|`$ (`relative_l2`; the denominator is 1 for a constant field). The state of the **best**
validation relative L2 is installed at the end, not the last one.

**Validation without `val_samples`.** With five or more fields the last tenth (at least one) is held out
(`val_source = "holdout"`); with fewer, validation reuses the training fields (`val_source = "train"`); with `val_samples`
it is `"given"`.

**One domain per field.** `set-field` and `tessellation` have `multi_domain = True`: `domain` and `val_domains` may be
sequences, one `Domain` per field, so a codec trains on fields that each have their own mesh or point set. Before the first step, `fit` builds the
structures of every distinct training and validation domain once (distinct by object, then by `sha256()`, which a `Domain`
computes once) and raises the codec's `DomainCache` bounds to hold them all for the run; the bounds return to 64 when `fit`
returns or raises, so encoding and decoding keep the bound. `train_seconds` measures the steps only. The memory is held for the
whole run: measured on a 160,000-value mesh with release 0.01.001, 2.7 MiB per mesh for `set-field` (leaf 256) and 21.7 MiB
for the `tessellation` codec (peak 33.9 MiB while building;
[pull request 18](https://github.com/fsantibanezleal/CAOS_Teselado/pull/18) reports about 22 MiB a mesh for the
tessellation), so size the training set to the memory. Before this the cache evicted at
64 domains and a batch drawn over hundreds of meshes rebuilt about four structures in five, seconds per step. A codec that trains on one grid raises `ValueError` ("fsq trains on one grid") for distinct
domains; identical domains collapse to one. Length mismatches, `val_samples` without `val_domains` for a sequence, and
`val_domains` without `val_samples` raise `ValueError`; a field of the wrong shape names its index.

For `vqvae`, a batch must give at least `codebook_size` latent vectors for the k-means initialization, else `ValueError`.

## The scale of each codec family

Every learned codec stores a pair `(lo, hi)` with its weights. What the pair is, and what the network sees, depends on
the family:

| Codecs | Stored `(lo, hi)` | Network input and target |
|---|---|---|
| `vqvae`, `fsq`, `rfsq`, `ae-predictor` | The value range of the training fields | Values mapped to [-1, 1]: $`x_s = 2 (x - \text{lo}) / (\text{hi} - \text{lo}) - 1`$ |
| `set-field` | $`(-s, s)`$ with $`s`$ the deviation scale below | Deviations from the patch mean divided by $`s`$ (that is, times $`2 / (\text{hi} - \text{lo})`$) |
| `tessellation`, `tesela` | The value range of the training fields | Each patch's deviations divided by the patch's own quantized gain (see [tessellation_theory.md](tessellation_theory.md)); the pair does not scale them |

The deviation scale of `set-field` is the root mean square of the patch deviations over every value of every training
field, each field cut by its own tessellation (`patch` on grids, `leaf` on meshes and point clouds), padding excluded:

```math
s = \sqrt{\frac{1}{N} \sum_{k} \sum_{p} \sum_{i \in p} \left( x_k[i] - \operatorname{mean}_p(x_k) \right)^2 }
```

with $`N`$ the number of values counted, and $`s = 1`$ when every patch is constant. It is accumulated in float64, one field
at a time, so the training set is never stacked. Scaling the fields by $`c`$ scales $`s`$ by $`|c|`$; adding a constant leaves it
unchanged. The value range is the wrong scale here: on fields whose deviations are small against their range the scaled
input is tiny beside the Fourier features of the coordinates, and the network stays at the patch means (measured on
synthetic fields of range about 900 times the deviation RMS, in `tests/learned/test_set_field_scale.py`, and on 7 of 21
models trained on public simulation data, [issue #29](https://github.com/fsantibanezleal/CAOS_Teselado/issues/29)).

Measured after the change, 3,000 steps on an RTX 4070 Laptop, validation relative L2 over that of the patch means alone:
PDEBench diffusion-reaction at patch 16 0.824, 0.777 and 0.686 for seeds 0, 1 and 2 (1.000 before, at 29,000 steps);
PDEBench shallow water at patch 8 0.348 (0.803 before, at 3,000 steps); AirfRANS pressure at leaf 256 0.840, with 48
training meshes (1.081 before, with 128 training meshes and 5,000 steps).

A state written by an earlier release stores the value range and keeps decoding the same bytes: `set-field` reads
`(lo, hi)` only as the scale $`2 / (\text{hi} - \text{lo})`$.

## The training record

`fit` returns a dictionary, also kept as `codec.training_record`:

| Key | Content |
|---|---|
| `steps`, `epochs`, `batch`, `lr`, `seed`, `device`, `precision` | The settings (an epoch is `len(train fields)` drawn crops) |
| `val_rel_l2` | The best validation relative L2 (equal to the minimum of `curve`) |
| `selected_step` | The step of that state |
| `final_train_loss` | The loss of the last step |
| `n_train`, `n_val`, `val_source` | Field counts and where validation came from |
| `lo`, `hi` | The scale pair stored in the state (the value range; `(-s, s)` for `set-field`, see above) |
| `curve` | `[[step, relative L2], ...]` at every evaluation |
| `train_seconds`, `eval_seconds` | Wall time of the training steps and of the evaluations (the first excludes evaluation) |
| `val_rel_l2_mean` | For `set-field` and `tessellation` only: the relative L2 of the **patch means alone**, each patch or node predicted by its own mean. It does not depend on the network |

`val_rel_l2_mean` is the reference a network must beat. A trained network whose `val_rel_l2` is not below it adds nothing
over the patch means; the adaptive choice of the tessellation then stores no quantizers.

Measured with release 0.01.000, which scaled `set-field` by the value range (release 0.01.003 replaced that scale): 40
random point clouds of 5000 to 12000 points (seed 7), `set-field` leaf 256, trained on 36 with validation on 4, 600 steps,
evaluation every 200, CPU:
`curve` [[200, 0.5367], [400, 0.5467], [600, 0.5533]], `val_rel_l2_mean` 0.5335, `val_rel_l2` 0.5367 selected at step 200,
peak resident memory 519 MB ([pull request 8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8));
`train_seconds` 90.9 and `eval_seconds` 0.2 (measured by the authors with release 0.01.000). On those synthetic point clouds
the network did not beat the patch means, and the record shows it. Contrast, on real fields with GPU training (400 train
fields, 4000 steps, the turbulent radiative layer case, measured by the authors with release 0.01.000): `set-field` 0.1795
against a mean reference of 0.2185 and `tessellation` 0.2228 against 0.2504; both curves still fell at 4000 steps, and the
step times on the shared GPU were 27 ms and 89 ms. The `set-field` figure belongs to the earlier scale; the current one is in
"The scale of each codec family" above. The `tessellation` training has not changed since.

## Checkpoints

```python
from teselado.learned import save_checkpoint, load_checkpoint

ck = save_checkpoint(codec, "weights.pt")             # a Checkpoint named tuple
codec2 = load_checkpoint("weights.pt", ck.sha256, ck.bytes)
```

`save_checkpoint(codec, path, training=None)` writes a `torch.save` file with the schema `teselado.learned-checkpoint/v1`:
the architecture (name, parameters, number of parameters), the training and metrics objects, the scale `[lo, hi]`, the
`state_sha256` and the weights. It returns `Checkpoint(bytes, sha256, architecture, training, metrics)`, the objects the
product's checkpoint manifest (contract checkpoint-manifest 1.0.0) records; the product adds the split hash. `training`
defaults to the record of the last `fit`; a codec without a record and without `training=` raises `ValueError`; the
record must hold `epochs, steps, batch, lr, seed, device, precision`. The metrics are `val_rel_l2` and, when present,
`codebook_usage` and `perplexity`.

`load_checkpoint(path, sha256, nbytes=None)` refuses a size or a hash that differs from the manifest **before** it reads
anything (`ValueError` naming both values), loads with `weights_only=True`, builds the registered codec class, loads the
weights and checks that the loaded state hashes to the recorded `state_sha256`. A checkpoint is therefore verified twice: the
file by its hash, the state by its own.

## The training fingerprint

`teselado.training_abi` (core, no torch) states what `fit` trains and how a checkpoint loads, per codec. `of(codec_id)`
returns the pair (number, release since): models trained by any release from that release on, while the number of their
codec is unchanged, are the same models, so a consumer compares the pair of each codec, not the engine version, to decide
that a trained model is stale.

| Codec | `of(...)` |
|---|---|
| `set-field` | `(2, "0.1.3")`: the deviation scale became their RMS |
| every other id (also an unknown one) | `(TRAINING_ABI, TRAINING_ABI_SINCE)`, that is `(1, "0.1.1")` |

When to add or bump an entry: if what `fit` trains or how a checkpoint loads changed for one codec, give that codec its
own entry in `training_abi.py` with the next release; if it changed for every learned codec, bump `TRAINING_ABI` and
`TRAINING_ABI_SINCE`. A change that does neither needs no entry. A test (`tests/learned/test_training_abi.py`) pins the
hash of every module under `teselado/learned/`: when one changes it fails until the pin is updated, after the decision
above. A release that changes only the certified recovery (0.01.002) leaves every pair as it was.

## Platform keys of pinned hashes

A byte or state hash of a learned codec depends on how torch rounds on the machine. The tests that pin one (the byte pin of
`set-field` and the state pin of the training test) carry a platform key
`(sys.platform, platform.machine(), torch.__version__)` and skip elsewhere with a reason; the key can be overridden with the
environment variable `TESELADO_TEST_PLATFORM_KEY="a|b|c"` to force the skip. The pins were recorded with 2 torch threads
(the conftest of the learned tests sets 2). Tests that compare two runs inside one process stay unguarded. The same rule
holds for the product: a learned description's bytes are reproducible on the machine and library versions that made them
([pull request 8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8)). For this reason a result record of a learned codec should carry its platform.

## Training the `tesela` codec

`TeselaCodec` holds a `TessellationCodec` as its base; `fit`, `init_untrained`, `load_state`, `save_state`,
`state_sha256` and `training_record` reach it, and `TeselaCodec.with_base(trained_tessellation, **params)` builds the full
codec around a trained base. The certified wrapper itself has no state.

Sources: `teselado/learned/train.py`, `base.py`, `checkpoint.py`, `teselado/codecs/residual.py`,
`tests/learned/test_training_abi.py`, `tests/learned/test_set_field_scale.py`, pull requests
[8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8), [18](https://github.com/fsantibanezleal/CAOS_Teselado/pull/18)
and [30](https://github.com/fsantibanezleal/CAOS_Teselado/pull/30),
[issue 29](https://github.com/fsantibanezleal/CAOS_Teselado/issues/29).
