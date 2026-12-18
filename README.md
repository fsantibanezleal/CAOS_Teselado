# teselado

Error-bounded discrete descriptions of physical fields: tessellations, symbols per patch and side information, with
recovery that holds a pointwise bound chosen by the user and keeps patch integrals within a declared tolerance.

The engine behind [Tesela](https://github.com/fsantibanezleal/CAOS_Tesela). Work in progress; the first release is 0.1.0.

## What it does

A field on a grid, a latitude-longitude grid, a 2D triangle mesh or a point cloud becomes a short, self-describing
byte string (a description) that decodes to values within `eps` of the source everywhere. Every codec checks the
bound itself (it decodes inside `encode`) and stores any value it could not hold exactly, so the guarantee is
verified, not assumed. Version 0.1.0 ships the core: domains, region trees (quadtree, octree, kd-tree), dual
quantization, static-model ANS entropy coding with `constriction`, the description container, error and spectral
metrics, the codec registry and the Lorenzo codec.

## Install

```
pip install teselado
```

The core depends on numpy and constriction only. Extras: `teselado[codecs]` (external codecs), `teselado[learned]`
(learned tokenizers), `teselado[dev]` (tests and lint).

## Example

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

## Container layout

`b"TSD1" + uint32_le(len(header)) + header + streams`. The header is canonical JSON (sorted keys, compact
separators, UTF-8) that validates against `teselado/schemas/description.schema.json` (contract description 1.1.0):
codec id and parameters, the domain with its content hash, the value dtype and range, the bound, optional
conservation, the streams with offsets, bytes and counts, progressive prefixes, and `payload_bits`. The streams follow
in header order; `payload_bits` is eight times their total size, so it is the rate of the field.
`Description.from_bytes` checks the magic, the header length, the JSON, the schema, the canonical form, contiguous
offsets, `payload_bits`, the prefix rules and that the bytes after the header are exactly the streams.

## Links

- Product: https://github.com/fsantibanezleal/CAOS_Tesela
- Issues: https://github.com/fsantibanezleal/CAOS_Teselado/issues
- Changelog: [CHANGELOG.md](CHANGELOG.md), contributing: [CONTRIBUTING.md](CONTRIBUTING.md)

MIT licensed.
