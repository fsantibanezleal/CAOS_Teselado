# The description container

A description is one byte string: a header that states what the codec, the domain and the bound are, and the streams that
carry everything that varies per field. The header is validated against a JSON schema shipped with the package
(`teselado/schemas/description.schema.json`, contract description 1.2.0) and against container rules the schema cannot
state. The code is `teselado/description.py`.

## Byte layout

```
offset  size  content
0       4     magic  b"TSD1"
4       4     uint32 little endian: length H of the header in bytes
8       H     the header: canonical JSON in UTF-8
8 + H   ...   the streams, concatenated in header order
```

The header is canonical: `json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`
encoded as UTF-8. A header that parses but is not byte-identical to its canonical form is refused, so a description has
exactly one serialization and its bytes are a function of its content.

## Header fields

| Field | Content |
|---|---|
| `schema` | The constant `"teselado.description/v1"` |
| `codec.id` | The registry id of the codec that wrote it (`^[a-z0-9][a-z0-9-]*$`) |
| `codec.engine_version` | The `teselado` version that wrote it (`major.minor.patch`) |
| `codec.params` | The parameters fixed for every field of a case (patch size, order, codebook id, `state_sha256` of a trained codec); never a per-field value |
| `domain.kind` | `grid`, `latlon`, `mesh2d` or `pointcloud` |
| `domain.shape` | The array shape (1 to 3 integers) for grid and latlon; absent otherwise |
| `domain.n_values` | The number of values; equals the product of `shape` when a shape is given |
| `domain.sha256` | The content hash of the domain (kind, shape, spacing, coordinates, connectivity, weights), 64 hex digits |
| `value.dtype`, `value.min`, `value.max` | The dtype of the source and of the decoded field (`float32` or `float64`) and the value range |
| `bound.norm` | The constant `"linf"` |
| `bound.eps` | The absolute pointwise bound: every decoded value is within `eps` of the source value |
| `bound.eps_rel` | `eps` divided by the reference range the caller gave, or `null` for an absolute bound |
| `conservation` | `null`, or `{tau, regions, n_regions, weights}`: the tolerance on every region integral, the region kind (`leaves`, `blocks`, `given`), their number and the weight kind (`cell-volume`, `cos-latitude`, `lumped-area`, `given`) |
| `streams` | The list of streams, below |
| `prefixes` | The progressive prefixes, coarse to fine; empty when the description is not progressive |
| `payload_bits` | Eight times the sum of the stream bytes: the rate of the field, header excluded |
| `crc32` | Since contract 1.2.0: the CRC-32 of the header itself, computed over its canonical JSON without this property |

Each stream entry has `name` (`^[a-z0-9][a-z0-9_.-]*$`), `role` (`tree`, `symbols`, `residual`, `escapes`, `side`,
`lossless`, `external`, `prefix`), `coder` (`ans-static`, `ans-classes`, `raw`, `zstd`, `external`), `offset`, `bytes`, `count` (the
number of symbols or values) and, since contract 1.1.0, `crc32` (the CRC-32 of the stream's bytes). Each prefix entry has
`level`, `streams` (how many leading streams it needs), `bits` (their payload bits) and `bound` (the certified pointwise
bound of the field decoded from the prefix alone).

The header holds only what the codec, its parameters, the domain and the bound fix. `crc32` and the offsets are integrity
and layout fields, not information about the field, and stay out of `payload_bits` like the rest of the header. The
parameters of a learned codec do not contain its weights: the weights are shared decoder state, identified by
`state_sha256`.

A real header (a 32 x 32 float32 grid, Lorenzo, written by `get("lorenzo").encode`; 1091 container bytes, header 653
bytes):

```json
{"bound":{"eps":0.3443643569946289,"eps_rel":null,"norm":"linf"},"codec":{"engine_version":"0.1.0","id":"lorenzo","params":{"order":1}},
 "conservation":null,"domain":{"kind":"grid","n_values":1024,"sha256":"dded4508...a876a4","shape":[32,32]},
 "payload_bits":3440,"prefixes":[],"schema":"teselado.description/v1",
 "streams":[{"bytes":430,"coder":"ans-static","count":1024,"crc32":2944773568,"name":"residual","offset":0,"role":"residual"},
            {"bytes":0,"coder":"raw","count":0,"crc32":0,"name":"escapes","offset":430,"role":"escapes"}],
 "value":{"dtype":"float32","max":13.66141128540039,"min":-20.7750244140625}}
```

(The sha256 is shortened here; the values are the output of the command with version 0.1.0. A later version writes its own
number in `engine_version` and, since contract 1.2.0, adds the header's `crc32`.)

## Streams of the offset mechanism

A `certified` (or `tesela`) description with `codec.params.mechanism = "offset"` records `mechanism`, `offset_count` (K)
and `offset_choice`, and none of `beta`, `anchor`, `offsets`, `target_prediction`, `exact_regions` or `anchor_base`.
Its streams are those of the base description at `eps_q` under `base.`, with `base.residual` holding the codes on the
chosen offsets and `base.escapes` empty, then `offsets` last, unless K is 1. The base's prefixes are unchanged. An
`offset-grid` description has the same streams and `conservation: null`, and records `offset_count`.

The `offsets` stream (role `side`, `count` the number of regions R, one index in `0..K-1` per region in label order) uses
the smaller of two coders, named by the header: `ans-static`, or `raw`, the indices at `ceil(log2 K)` bits each, most
significant bit first, padded with zeros to a whole byte. A decoder refuses an index outside `0..K-1`, a wrong length
and nonzero padding bits.

## Stream coders

* **`ans-static`**: integers coded with a static-model asymmetric numeral system (reference 20) through `constriction`
  (`teselado.entropy.encode_ints`). Layout: a varint with the number of distinct symbols (0 for an empty input, a single zero
  byte), the zigzag varint of the smallest symbol and of each gap between consecutive distinct symbols, a varint count per
  distinct symbol, then the compressed words as little-endian uint32 (none when only one symbol is distinct). The decoder
  refuses a table that is not strictly increasing, counts that do not sum to the expected count, a word count that is not a
  multiple of four, and words left over after decoding. Measured: the payload is within 1 percent plus 64 bytes of the
  empirical entropy (asserted by `tests/core/test_entropy.py`).
* **`ans-classes`** (since contract 1.2.0): a `residual` stream coded by its differences or by entropy classes on a
  pruned tree, byte by byte below. The bytes of an `ans-static` payload of at least one symbol never start with `0x00`
  (their first varint is the number of distinct symbols), so a payload that starts with `0x00` and holds at least one
  value is this form: a decoder reads which form it has from the payload and needs no codec parameter.
* **`raw`**: little-endian fixed-width values (the `escapes` stream and the `tree` flag bits), or the packed indices of
  the `offsets` stream above.
* **`zstd`**: a zstandard frame (the `lossless` stream of the `zstd` codec).
* **`external`**: the bytes of another compressor (SZ3, ZFP, SPERR).

The `escapes` stream (`EscapeCoder`) is a varint count $`n`$, a varint length of the index block, an `ans-static` index block
(the first index and the gaps), then $`n`$ source values as raw little-endian numbers of the source dtype. No escapes: zero
bytes. Its coder is `raw` because the schema's coder enumeration has no mixed value.

## The classed residual (`ans-classes`)

The *scan layout* of a domain is known to both sides: the grid shape of a grid or latitude-longitude grid, and for a mesh
or point cloud one axis holding the values in `point_order(domain)`. The *symbols* are the codes of the residual laid out
that way, or their first differences along every axis (zero outside, int64 with wrap-around, undone by cumulative sums).

```
byte 0        0x00
byte 1        format: bit 0 set when the symbols are differences; the other bits zero
varint        C, the number of classes (1 to 64)
C = 1:        one ans-static payload of all the symbols in scan order, to the end of the stream
C > 1:        varint length, then the split flags block
              varint length, then an ans-static payload of the class of every leaf
              C times: varint length, then the ans-static payload of the class's symbols
```

The tree is binary in one dimension, quad in two and oct in three. Its finest nodes are cells of side 16 (1-D) or 4 (2-D
and 3-D) and the levels double up to 1024 (1-D), 64 (2-D) and 32 (3-D); a node at the end of an axis may be partial. The
array is covered by the nodes of the coarsest level, and a node that is split is replaced by the nodes of the next finer
level inside it.

* **Split flags**: one flag per existing node of every level above the finest, coarsest level first, C order inside a
  level (a node exists when its parent is split). The first byte of the block says how they are written: `0`, packed bits,
  most significant first, padded with zero bits to a byte; or `1`, an `ans-static` payload of the flags.
* **Leaf classes**: one class per leaf, in the same order of levels and in C order inside a level. The classes are
  numbered by first appearance in that order and every class has a leaf.
* **Class payloads**: the symbols of all the values under the leaves of the class, in scan order (C order of the array).

A decoder refuses an unknown format bit, a number of classes outside 1 to 64, flags that end before the tree does or
continue after it, a class outside 0 to C-1, a class without a leaf, symbol counts that do not equal the number of values
they cover (read from each table before anything is allocated), a truncated block and bytes after the last block.
`teselado.residual_coding.class_map(data, layout)` reads the leaves and their classes without decoding the symbols.

## Checks on read

`Description.from_bytes(data)` raises `DescriptionError` naming the failed check:

1. the magic is `TSD1` and the container holds at least 8 bytes;
2. the header length fits in the container;
3. the header is valid UTF-8 and valid JSON with no non-finite constant (`NaN`, `Infinity`);
4. the header validates against the schema (required keys, no extra keys, enumerations, patterns, ranges);
5. stream names are unique; offsets start at 0 and are contiguous in order;
6. `payload_bits` is eight times the stream bytes;
7. `domain.n_values` equals the product of `domain.shape`;
8. the prefix rules hold: every prefix needs at most as many streams as exist; levels strictly increase; stream counts do
   not decrease; bits do not decrease; bounds do not increase;
9. the header is in canonical form;
10. the bytes after the header are exactly the streams (neither truncated nor trailing bytes);
11. every stream that carries `crc32` matches it;
12. a header that carries `crc32` matches it. A header without the property, written before contract 1.2.0, is accepted.

A codec's `decode` adds: the codec id equals the header's, the domain hash equals `domain.sha256()`, the parameters
re-validate from the header, and (for a trained codec) `state_sha256` equals the state in memory.

Without the CRC (contract 1.0.0), 300 random single-bit flips in the streams of a 64 x 64 Lorenzo description were refused in
283 cases and decoded silently to a wrong field in 17; with the CRC-32 per stream all 300 are refused
([pull request 1](https://github.com/fsantibanezleal/CAOS_Teselado/pull/1); `tests/core/test_description.py`,
`test_every_single_bit_flip_in_the_streams_of_a_real_description_is_detected`). The CRC is an integrity check against
accidents, not an authentication.

## Prefixes and truncation

A progressive codec (`rfsq`, `tessellation`, and `tesela` through its base) records one prefix per level. For `tesela` the
anchor stream, when present, leads and every base prefix then needs one more stream and carries the anchor's bits.
`Description.truncate(n)` returns a copy with the first `n` streams, `payload_bits` recomputed and only the prefixes whose
stream count is at most `n` kept; it round-trips through `to_bytes` and `from_bytes`. The full `decode` of a truncated
description raises `DescriptionError` for the first missing stream, while `decode_prefix(description, domain, level)` reads what
is there. A codec without prefixes refuses `decode_prefix` ("not progressive").

## Reading a description

```python
import json
import numpy as np
from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain

x = np.cumsum(np.random.default_rng(0).normal(size=(32, 32)), axis=0).astype("float32")
domain = Domain.grid(x.shape)
eps = 1e-2 * float(x.max() - x.min())
blob = get("lorenzo").encode(x, domain, eps).to_bytes()

d = Description.from_bytes(blob)                      # every check above runs here
print(d.header["codec"]["id"], d.header["payload_bits"], d.bpv)
for s in d.header["streams"]:
    print(s["name"], s["role"], s["coder"], s["bytes"])
print(len(d.stream("residual")))                      # the bytes of one stream
bad = bytearray(blob)
bad[-1] ^= 1                                          # flip one bit in the last stream
try:
    Description.from_bytes(bytes(bad))
except ValueError as exc:
    print("refused:", type(exc).__name__)
```

Sources: `teselado/description.py`, `teselado/schemas/description.schema.json`, `teselado/entropy.py`,
`teselado/codecs/base.py`, `tests/core/test_entropy.py`, `tests/core/test_description.py` and
[pull request 1](https://github.com/fsantibanezleal/CAOS_Teselado/pull/1).
