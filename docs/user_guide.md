# User guide

This guide takes a reader from installation to every family of codec. Each Python block is complete and runs as written;
the blocks that need an extra say so. For the theory see [certified_recovery_theory.md](certified_recovery_theory.md) and
[tessellation_theory.md](tessellation_theory.md); for every codec, [codecs.md](codecs.md).

## Prerequisites

* Python 3.11 or newer.
* A field that is a float32 or float64 NumPy array, finite everywhere, and its domain.
* A bound `eps` in the units of the field. Pick it as a fraction of the value range, for example
  `eps = 1e-3 * (x.max() - x.min())`.

## Install

```
pip install teselado                  # core: numpy and constriction
pip install "teselado[codecs]"        # + zstd, sz3, zfp, sperr  (pysz, zfpy, hdf5plugin, h5py, zstandard)
pip install "teselado[learned]"       # + the learned codecs and the torch decoder platform (torch, vector-quantize-pytorch, einops)
pip install "teselado[dev]"           # + pytest, ruff, jsonschema, build, scipy (to run the tests)
```

Extras combine: `pip install "teselado[codecs,learned]"`. This guide describes release 0.01.006 (PyPI 0.1.6). To work on the
source, install from a clone of the repository, `pip install -e ".[dev,codecs,learned]"`. For a CPU-only torch, install it first from the
PyTorch CPU index (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) as the CI does.

| Extra | Gives you | Fails with |
|---|---|---|
| none | domains, trees, `lorenzo`, `patch-pca`, `shape-gain-vq`, `legendre`, `certified`, baselines, metrics, container | |
| `codecs` | `zstd`, `sz3`, `zfp`, `sperr` | `ImportError` naming `pip install teselado[codecs]`, when the codec is constructed |
| `learned` | `vqvae`, `fsq`, `rfsq`, `ae-predictor`, `set-field`, `tessellation`, `tesela`, `fit`, checkpoints, `backend="torch"` | `ImportError` naming `pip install "teselado[learned]"` on `import teselado.learned`; `ValueError` for `backend="torch"` |

## 1. First description

```python
import numpy as np
from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain
from teselado.metrics import max_err_over_eps

x = np.cumsum(np.random.default_rng(0).normal(size=(256, 128)), axis=0).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-3 * float(x.max() - x.min())

codec = get("lorenzo")
blob = codec.encode(x, domain, eps).to_bytes()            # the container bytes
d = Description.from_bytes(blob)                          # checks magic, header, schema, CRC-32 of the header and of every stream
y = codec.decode(d, domain)                               # needs the same domain (its hash is in the header)
print(len(blob), "bytes,", round(d.bpv, 3), "payload bits per value")
print("largest error over eps:", max_err_over_eps(x, y, eps))     # at most 1.0
assert np.abs(y.astype("float64") - x).max() <= eps
```

`bpv` is the payload bits per value, the header excluded. The decoded field has the source dtype and shape.

### Coding the residual by differences and classes

Where the spread of the residual changes across a field, `residual_coding="adaptive"` lets the encoder code it by its
differences or with a few entropy classes, and it is never longer than the default ([codecs.md](codecs.md#coding-the-residual)).

```python
import numpy as np
from teselado.codecs import get
from teselado.domain import Domain
from teselado.residual_coding import class_map, scan_layout

rng = np.random.default_rng(0)
x = np.cumsum(rng.normal(size=(256, 128)), axis=0)
x[128:] += 8.0 * rng.normal(size=(128, 128))     # the lower half is much rougher than the upper one
x = x.astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-3 * float(x.max() - x.min())

for mode in ("plain", "adaptive"):
    desc = get("lorenzo", residual_coding=mode).encode(x, domain, eps)
    coder = desc.header["streams"][0]["coder"]
    print(mode, coder, len(desc.stream("residual")), "bytes of residual")
    y = get("lorenzo").decode(desc, domain)        # the decoder needs no parameter
    assert np.abs(y.astype("float64") - x).max() <= eps

info = class_map(desc.stream("residual"), scan_layout(domain))
print("classes:", info["n_classes"], "leaves:", len(info["leaves"]), "differences:", info["differences"])
```

It prints:

```
plain ans-static 29177 bytes of residual
adaptive ans-classes 26584 bytes of residual
classes: 2 leaves: 8 differences: True
```

A trained learned codec switches without retraining, `codec.variant(residual_coding="adaptive")`, over the same state.

## 2. Domains

A domain says where the values live and gives the quadrature weights. All domains hash their content, and a description
refuses to decode on another domain.

```python
import numpy as np
from teselado.codecs import get
from teselado.domain import Domain

rng = np.random.default_rng(1)

# a latitude-longitude grid: weights cos(lat) dlat dlon, in degrees
lat, lon = np.linspace(-87.0, 87.0, 30), np.linspace(0.0, 354.0, 60)
sphere = Domain.latlon(lat, lon)
t = (30 * np.cos(np.deg2rad(lat))[:, None] + 3 * np.sin(np.deg2rad(lon))[None, :]).astype("float32")

# a 2D triangle mesh: a jittered structured mesh, weights are lumped areas
nx, ny = 24, 20
gx, gy = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
pts = np.stack([gx.ravel(), gy.ravel()], axis=1) + 0.003 * rng.standard_normal((nx * ny, 2))
i = np.arange(nx * ny).reshape(nx, ny)
a, b, c, e = i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:]
tri = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, e, c], -1).reshape(-1, 3)])
mesh = Domain.mesh2d(pts, tri)
m = (np.sin(6 * pts[:, 0]) + pts[:, 1] ** 2).astype("float32")

# a point cloud with optional weights
cloud = Domain.pointcloud(rng.uniform(size=(500, 3)))
p = rng.normal(size=500).astype("float32")

for name, dom, field in [("latlon", sphere, t), ("mesh2d", mesh, m), ("pointcloud", cloud, p)]:
    eps = 1e-3 * float(field.max() - field.min())
    for cid in ("lorenzo", "legendre"):
        codec = get(cid)
        d = codec.encode(field, dom, eps)
        y = codec.decode(d, dom)
        print(name, cid, round(d.bpv, 3), float(np.abs(y.astype("float64") - field).max() / eps))
```

Values are in the canonical order: C order for grids and latitude-longitude grids (`[lat, lon]`), node order for meshes and
point clouds. Meshes and point clouds are scanned in a Morton order by the codecs that need a scan.

## 3. Patch codecs and their state

`patch-pca` and `shape-gain-vq` need a state fitted on training fields of the same shape; `legendre` needs none. The state is a
byte string with a SHA-256 that every description records.

```python
import tempfile, os
import numpy as np
from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain

rng = np.random.default_rng(2)
yy, xx = np.mgrid[0:64, 0:64] / 64.0
make = lambda: (np.sin(2 * np.pi * (xx * rng.uniform(1, 3) + rng.uniform()))
                + 0.5 * np.cos(2 * np.pi * yy * rng.uniform(1, 3))).astype("float32")
train = [make() for _ in range(20)]
domain = Domain.grid((64, 64))
x = make()
eps = 1e-3 * float(x.max() - x.min())

pca = get("patch-pca", patch=8, max_components=16).fit(train, domain)   # fit returns the codec
d = pca.encode(x, domain, eps)
print("patch-pca", round(d.bpv, 3), "state", pca.state_sha256[:12])

path = os.path.join(tempfile.mkdtemp(), "pca.state")
pca.save_state(path)
other = get("patch-pca", patch=8, max_components=16)
other.load_state(path)                                                    # refuses a different codec or setting
y = other.decode(Description.from_bytes(d.to_bytes()), domain)           # the same state hash is required
assert np.abs(y.astype("float64") - x).max() <= eps

poly = get("legendre", patch=8, max_degree=3)
print("legendre", round(poly.encode(x, domain, eps).bpv, 3))
```

Decoding with a state whose hash differs from the one in the description raises `DescriptionError`.

## 4. Established compressors (extra `codecs`)

```python
import numpy as np
from teselado.codecs import get
from teselado.domain import Domain

yy, xx = np.mgrid[0:96, 0:128] / 128.0
x = (np.sin(9 * xx) * np.cos(7 * yy) + 0.01 * np.random.default_rng(3).normal(size=xx.shape)).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-3 * float(x.max() - x.min())

for cid in ("zstd", "sz3", "zfp", "sperr"):
    codec = get(cid)
    d = codec.encode(x, domain, eps)
    y = codec.decode(d, domain)
    print(cid, round(d.bpv, 3), float(np.abs(y.astype("float64") - x).max() / eps))
```

`zstd` is lossless (it ignores `eps`); `zfp` reports an error well below `eps` because its accuracy mode is conservative;
`sperr` raises `NotApplicableError` on a 1D array or on any axis shorter than 2. On a mesh or a point cloud `sz3` and `zfp`
take the values along the Morton order of the points; `get("sz3", value_order="stored")` gives them as they are stored,
which is shorter on some meshes.

## 5. The certified recovery: a bound and the region integrals

`certified` wraps a base codec. `tau` is the tolerance on the weighted integral of every region (blocks of 16 x 16 cells by
default). It must exceed the decoder tolerance times the largest region weight; `tau = 0.01 * eps * W` with `W` the weight of
a region is a working choice used by the product.

```python
import numpy as np
from teselado.certify import recovery_inputs, regions_for
from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain
from teselado.metrics import integral_error_over_tau, max_err_over_eps

x = 5.0 + np.cumsum(np.random.default_rng(4).normal(size=(128, 128)), axis=0).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-3 * float(x.max() - x.min())
W = 16 * 16 * float(domain.weights()[0])             # the weight of a 16 x 16 region (cell volume 1)
tau = 0.01 * eps * W

codec = get("certified", base="lorenzo")              # mechanism "auto": here the offsets of the quantizer
d = codec.encode(x, domain, eps, tau=tau)             # verifies the bound and every integral before returning
d = Description.from_bytes(d.to_bytes())
y = codec.decode(d, domain)

labels, n_regions = regions_for(domain, "blocks", 16)
p = d.header["codec"]["params"]
print("regions:", n_regions, " mechanism:", p["mechanism"], " offsets per region:", p["offset_count"])
print("max error / eps:", max_err_over_eps(x, y, eps))
print("max integral error / tau:", integral_error_over_tau(x, y, domain.weights(), labels, n_regions, tau))
plain = get("lorenzo").encode(x, domain, eps)
print("bits per value: certified", round(d.bpv, 3), " plain lorenzo", round(plain.bpv, 3))

r = recovery_inputs(d, domain)                        # what a browser decoder needs to redo the recovery
print(sorted(r)[:6], "...")
```

Both printed ratios are at most 1.0 by construction, and the encoder raises `RuntimeError` if it cannot make them so. The
baselines are registered under `lsq-projection` (keeps the integrals, may break the pointwise bound) and `tightened-bound`
(keeps both by shrinking the bound, at a larger rate). Two published methods that hold both are registered too:
`running-budget`, which gives every value the bound that the remaining error budget of its region allows (Jiao et al.,
doi:10.14778/3574245.3574255; parameters `level_base` 2.0, `early_share` 1.0 or 2.0, and `tighten`, the search of its
global bound), and `restore`, which runs a base codec and then stores source values exactly in every region out of tolerance (QPET, doi:10.14778/3742728.3742739;
parameters `base`, `base_params` and `tighten`). What differs from the papers is in [codecs.md](codecs.md).
Compare them on your field before choosing:

```python
import numpy as np
from teselado.codecs import get
from teselado.domain import Domain
from teselado.metrics import max_err_over_eps

x = 5.0 + np.cumsum(np.random.default_rng(4).normal(size=(64, 64)), axis=0).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-3 * float(x.max() - x.min())
tau = 0.01 * eps * 16 * 16

for cid in ("certified", "tightened-bound", "running-budget", "restore", "lsq-projection"):
    codec = get(cid, block=16)
    d = codec.encode(x, domain, eps, tau=tau)
    y = codec.decode(d, domain)
    print(cid, round(d.bpv, 3), "bits per value, max error / eps =", round(max_err_over_eps(x, y, eps), 3))
```

Options of `certified`: `mechanism` (`"auto"`, `"offset"`, `"projection"`; see [codecs.md](codecs.md)), `offset_count`
and `offset_choice` (the offset mechanism), and for the projection `beta` (a number, or `"auto"`), `anchor` (`"none"`, `"means"`, `"auto"`; use `"means"` or `"auto"` on a
field with a near-constant background; giving any of `beta`, `anchor`, `offsets` or `target_prediction` selects the projection), `offsets` (1, 2, 4, 8, 16, 32 or `"auto"`, the grid offsets a region chooses among on
a base such as `lorenzo`), `regions` (`blocks`, `leaves`, `given` with `labels=`), `block`, `functionals`
(1, or 3 to keep two moments as well), `base` and `base_params` (any registered codec; a base that carries a trained state
is passed to `with_base`, as in section 6).

## 6. Learned codecs and training (extra `learned`)

```python
import os, tempfile
import numpy as np
import teselado.learned                              # registers the learned codecs
from teselado.codecs import get
from teselado.domain import Domain
from teselado.learned import load_checkpoint, save_checkpoint

rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:32, 0:32] / 32.0
fields = [(np.sin(2 * np.pi * (xx * rng.uniform(1, 2) + rng.uniform())) + np.tanh((yy - 0.5) / 0.05)
           + 0.01 * rng.normal(size=xx.shape)).astype("float32") for _ in range(12)]
domain = Domain.grid((32, 32))
x = fields[-1]
eps = 1e-2 * float(x.max() - x.min())

codec = get("set-field", patch=8, width=16, siren_width=16)        # small widths so that the example is quick
record = codec.fit(fields[:-1], domain, steps=20, batch=4, eval_every=10, warmup=5)
print("validation relative L2:", round(record["val_rel_l2"], 4), " patch-mean reference:", round(record["val_rel_l2_mean"], 4))
print("curve:", [(s, round(v, 4)) for s, v in record["curve"]])

d = codec.encode(x, domain, eps)
y = codec.decode(d, domain)
print("bits per value:", round(d.bpv, 3), " max error / eps:", float(np.abs(y.astype("float64") - x).max() / eps))

ck = save_checkpoint(codec, os.path.join(tempfile.mkdtemp(), "set_field.pt"))
print("checkpoint:", ck.bytes, "bytes, sha256", ck.sha256[:12])
```

The record's `val_rel_l2` against `val_rel_l2_mean` says whether the network beats the patch means alone; see
[training.md](training.md). Twenty steps on a 32 x 32 field are an API example, not a model. The bound holds at any state: an
untrained network (`init_untrained(lo, hi)`) holds it too, at a higher rate.

A learned codec decodes in double precision by default, so another processor or a graphics card gets the same field up to
the last bit of a few values, and the bound holds there too: [architecture.md](architecture.md) has the measurement
(decoder platforms). A wrapper over a learned base runs its network where `base_device` says (`"cpu"`, default, or
`"cuda"`):

```python
from teselado.certify import CertifiedCodec

wrapped = CertifiedCodec.with_base(codec, block=8)          # the set-field codec fitted above
d = wrapped.encode(x, domain, eps, tau=eps * 8)
y = wrapped.decode(d, domain, base_device="cpu")            # "cuda" runs the network on the graphics card
```

### Progressive prefixes and certified bounds

```python
import numpy as np
import teselado.learned
from teselado.codecs import get
from teselado.domain import Domain

yy, xx = np.mgrid[0:32, 0:32] / 32.0
x = (np.sin(7 * xx) + np.tanh((yy - 0.5) / 0.05)).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-2 * float(x.max() - x.min())

codec = get("tessellation", width=16, siren_width=16, p_max=16, p_min=8).init_untrained(float(x.min()), float(x.max()))
d = codec.encode(x, domain, eps)
print("prefixes:", d.header["prefixes"])               # level, streams, bits, bound

short = d.truncate(d.header["prefixes"][0]["streams"])  # keep only the leading streams
y0 = codec.decode_prefix(short, domain, 0)               # decodes from the truncated description
bound = codec.prefix_bounds(short, domain, 0)            # a certified bound for every value
print("max |x - prefix| / eps:", float(np.abs(y0 - x).max() / eps), " largest certified bound / eps:", float(bound.max() / eps))
assert (np.abs(y0 - x) <= bound + 1e-9).all()
info = codec.inspect(d, domain)                          # leaves, levels, means, bounds, ideal bits per stream
print("leaves:", len(info["leaf_node"]), " streams:", list(info["stream_names"]))
```

### The full codec on the CPU or the GPU

```python
import numpy as np
import teselado.learned
from teselado.codecs import get
from teselado.domain import Domain
from teselado.learned import TeselaCodec

yy, xx = np.mgrid[0:32, 0:32] / 32.0
x = (np.sin(7 * xx) + np.tanh((yy - 0.5) / 0.05)).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-2 * float(x.max() - x.min())
tau = 0.01 * eps * 8 * 8

base = get("tessellation", width=16, siren_width=16, p_max=16, p_min=8).init_untrained(float(x.min()), float(x.max()))
tesela = TeselaCodec.with_base(base, block=8)             # the certified codec around a trained tessellation
d = tesela.encode(x, domain, eps, tau=tau)
y_numpy = tesela.decode(d, domain)                        # recovery in numpy (the reference)
y_torch = tesela.decode(d, domain, backend="torch", device="cpu")   # the same sum in torch float64; "cuda" on a GPU
print("numpy against torch, largest difference:", float(np.abs(y_numpy - y_torch).max()))
print("max error / eps:", float(np.abs(y_numpy.astype("float64") - x).max() / eps))
```

`backend="torch"` computes only the recovery (the offset sum, or the projection) on the device; a missing torch extra or an unavailable CUDA device is an error,
never a silent fallback.

## Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| `ImportError: ... pip install teselado[codecs]` | An established-compressor library is missing. Install the `codecs` extra. The error is raised when the codec is constructed |
| `ImportError: teselado.learned needs torch, ...` | Install `teselado[learned]` |
| `ValueError: backend "torch" needs the learned extra` | Same, for the decode backend. `device="cuda"` with a CPU-only torch raises as well |
| `NotApplicableError` | The codec does not run on that domain or shape (the message says why): `sperr` on 1D or an axis of 1; the patch codecs on meshes and point clouds; the convolutional learned codecs on anything but 2D grids and latitude-longitude grids |
| `DescriptionError: domain mismatch` | The description was written on another domain; decode with the domain that encoded it |
| `DescriptionError: ... crc32 ...` | The header or a stream was corrupted; the file is damaged |
| `DescriptionError: ... state ...` | A trained codec is loaded with a state whose SHA-256 is not the one in the description. Load the state (or checkpoint) that encoded it |
| `RuntimeError: ... has no state: call fit(...) or load_state(path) first` | A trainable codec was used before `fit` or `load_state`; or call `init_untrained` for an untrained rate |
| `ValueError: ... exceeds 2**52` | `eps` is too fine for the field's magnitude in float64. Raise `eps` or remove the offset of the field |
| `ValueError: tau ... must exceed the decoder tolerance times the largest region weight` | Raise `tau` or lower `delta` |
| `ValueError: eps must exceed the box ...` | `beta * eps` plus the tolerances leaves nothing for the base codec; lower `beta` |
| `ValueError: non-finite value ... at index ...` | The field has NaN or infinity at the named index. Fill them before encoding (a mask is outside the package) |
| The bytes of a learned description differ on another machine | By design: the encoder chooses the symbols in float32, which torch rounds differently across platforms. A description written in double precision decodes elsewhere to the same field up to the last bit of a few values, and its bound holds there; its bytes are reproducible on the same machine and library versions ([pull request 8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8)) |
| `test_set_field_bytes_unchanged` skipped | The pinned hash is platform specific and is skipped elsewhere |
| pytest fails at start in an environment with an old `zarr` or `numcodecs` plugin | Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (observed by the authors with release 0.01.000) |
| `tesela` encode takes tens of seconds | The recovery is the projection: `mechanism="projection"`, three functionals or one of `beta`, `anchor` and `offsets` was given, or the count of offsets passed 4096. Its automatic anchor and box share run the base 12 times, and each run codes every tree of the tree guard: 42 to 55 s on a 128 x 384 field on CPU ([measured here](tessellation_theory.md), section 9). Leave those parameters out, so that the offsets run the base once (0.8 to 6.0 s a field there), or fix both `beta` and `anchor` (3.2 to 4.4 s), or build the base with `tree_guard=False` (21 to 34 s) |

Sources of the figures above: [tessellation_theory.md](tessellation_theory.md), section 9, and
[pull request 8](https://github.com/fsantibanezleal/CAOS_Teselado/pull/8).
