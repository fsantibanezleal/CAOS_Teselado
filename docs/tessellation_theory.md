# Bound-targeted tessellation: theory

The `tessellation` codec chooses, for every field, which tiling of the domain to code and how many symbol levels each
patch stores, from the **actual coded bits** under the pointwise bound, and it records for every patch and every prefix of
its symbols a certified bound on the error of that prefix. The `tesela` codec puts the certified conservative recovery
([certified_recovery_theory.md](certified_recovery_theory.md)) on top of it: the offset of the quantizer of the residual,
since the tessellation has a residual grid. The decision logic is in `teselado/tessellate.py` (torch-free); the network
that produces the bits is in `teselado/learned/tessellation.py`; the coding of the residual is in
`teselado/residual_coding.py` (section 8.1). At the bounds measured, the coding of the residual, not the learned symbols,
gives most of the gain (section 9.1).

![A field, its residual, the classes named on a tree and the bytes of both codings](svg/residual_classes.svg)

The field of the figure is a 64 x 64 crop of a turbulent radiative layer density field (The Well, Ohana et al. 2024,
CC BY 4.0); it is described in section 8.1.

## 1. What is chosen and why the rate alone is the cost

A fixed patch size spends the same symbols on a smooth region and on a front. The tessellation codec lets each region of
the domain be one large patch or four (or two, on a k-d tree) smaller ones, and lets each patch store 0 to 4 residual
quantizer levels. Symbols used here: $`u`$ the field, $`p`$ a prediction, $`u - p`$ the residual, $`\varepsilon`$ the bound, $`s = 2\varepsilon`$ the
step of the residual's quantizer, $`q`$ its integer codes. The pointwise bound is held by an error-bounded residual after the prediction (the same final step as
every patch codec, `code_residual`: the residual $`u - p`$ is dual-quantized at $`\varepsilon`$). Distortion is therefore
fixed at the bound and the only quantity to minimize is the number of coded bits. The Lagrangian of rate-distortion
optimization, $`J = D + \lambda R`$ (Sullivan and Wiegand 1998, reference 21), reduces to $`J = R`$ here.

## 2. Candidate trees

* **`quad`** on grids and latitude-longitude grids: the quadtree of `RegionTree` over the index space. A node of side
  $`s \gt p_{\max}`$ is always split, a node of side $`s \le p_{\min}`$ is always a leaf. Nodes with $`p_{\min} \lt s \le p_{\max}`$
  are *decision nodes* and carry one flag in the `tree` stream. Defaults $`p_{\max} = 64`$, $`p_{\min} = 8`$. Nodes are
  indexed by Morton keys (reference 22).
* **`kd`** on meshes and point clouds: the deterministic median-split `KdTree` (median on the widest axis, stable, ties by
  index). A node of more than $`l_{\max}`$ points is always split, one of at most $`l_{\min}`$ points is always a leaf.
  Defaults $`l_{\max} = 1024`$, $`l_{\min} = 64`$.

Node ids are pre-order indices, so the flag stream is the pre-order traversal restricted to decision nodes.

## 3. Per-patch normalization and the bound grid

For a patch (a node $`n`$ with values $`u_i`$, $`i \in n`$) the encoder computes

```math
i_m = \operatorname{rint}\!\left(\frac{\bar u_n}{2\varepsilon}\right),\quad \hat m = 2\varepsilon\, i_m,\quad g = \max_i |u_i - \hat m|,
```
```math
j_g = \begin{cases} 0 & g \le \varepsilon \\ \min\!\big(255,\ \lceil 8\log_2 (g/\varepsilon)\rceil\big) & \text{otherwise}\end{cases},\qquad \hat g = \varepsilon\, 2^{j_g/8}\ (\hat g = 1 \text{ if } j_g = 0),\qquad y_i = \frac{u_i - \hat m}{\hat g}.
```

Here $`\bar u_n`$ is the patch mean, $`\hat m`$ its quantized value on the grid of width $`2\varepsilon`$, $`g`$ the largest deviation from
it, and $`\hat g`$ the gain rounded **up** on a logarithmic grid, so $`|y_i| \le 1`$. The bound grid is
```math
B(j) = \varepsilon\, 2^{j/8},\quad j = 0, \dots, 255,\qquad \text{bound\_index}(e) = \min\{j : B(j) \ge e\} \tag{1}
```
(`bound_value`, `bound_index`; an error index above 255 means $`\varepsilon`$ is too fine for the grid and the encoder raises).
Storing a bound index costs one symbol per patch and prefix, about one byte at most, instead of a float.

## 4. The network and the prefixes

The network `ResidualSetField` takes a patch as a **set** of points (the coordinates mapped to $`[-1,1]^2`$ of the patch's
bounding box, and the value $`y`$):

1. A set encoder: Fourier features of the coordinates concatenated with the value (references 17), a 3-layer MLP, masked
   mean pooling and a layer norm, then a linear head to $`z \in \mathbb{R}^6`$. The patch scale
   $`\kappa = (\log_2 n - 6)/6`$ ($`n`$ points in the patch) is concatenated to the pooled vector before the head.
2. A residual finite scalar quantizer with $`Q = 4`$ stages and levels $`(8,8,8,5,5,5)`$ (references 14 and 15): stage $`r`$
   quantizes what the earlier stages left, giving $`\hat z_r`$ and a digit per dimension; the prefix latent after $`r`$ stages is
   $`\hat z^{(r)} = \sum_{t \le r} \hat z_t`$.
3. A FiLM-conditioned sine decoder (references 18 and 19): three SIREN layers ($`\omega_0 = 30`$) on Fourier features of the
   coordinate, each layer modulated by a linear map of $`[\hat z^{(r)}; \kappa]`$.

The prediction with $`r`$ stages is
```math
p^{(r)}_i = \hat m + \hat g\,\operatorname{dec}\big(\hat z^{(r)}, \kappa; x_i\big), \qquad p^{(0)}_i = \hat m \tag{2}
```
and the patch's own prediction is $`p^{(l_n)}`$ with $`l_n \in \{0,\dots,4\}`$ the number of stages it stores. The training loss is the sum over every prefix of the
mean squared error of $`p^{(r)}`$ against $`y`$ over the unmasked points, $`\sum_r \text{MSE}(p^{(r)}, y)`$ (`_train_loss`). Every prefix of the symbols therefore decodes to a usable prediction.

## 5. The cost of a leaf

With the symbols of every candidate node and level computed once, `leaf_cost_parts` prices a node $`n`$ as one leaf with $`l`$
stages from static models of each stream:
```math
J_{\rm leaf}(n,l) = c_{\rm levels}(l) + c_{\rm means}(i_m - i_m^{\rm parent}) + c_{\rm gains}(j_g) + c_{\rm bounds}(j^{(0..l)}) + \sum_{t \lt l} c_{t}(\text{digits}) + c_{\rm residual}\big(u - p^{(l)}\big) \tag{3}
```
where each $`c_\bullet(a) = -\log_2\dfrac{c(a) + 1}{\sum c + |A|}`$ is the cost of symbol $`a`$ under the add-one smoothed counts of its
stream (a symbol outside the alphabet costs $`-\log_2 \frac{1}{\sum c + |A| + 1}`$), and the residual term is the cost of the
dual-quantized codes of $`u - p^{(l)}`$ at $`\varepsilon`$. A leaf with $`l = 0`$ stores no digits and its gain is canonically 0. The
means are coded as differences to the parent's mean index, the proxy used while the leaf order is not yet known.

### 5.1 The two forms of the residual

Under `residual_coding="adaptive"` (the default of `tessellation` from release 0.01.004) the residual codes $`q`$ of a
candidate node can be priced as they are or as their first differences, $`\Delta q`$: the difference along every axis of the
grid, zeros outside it (on meshes and point clouds, along the order of `point_order`). Neighbouring codes of a patch
prediction's residual often stay correlated, and differencing removes that; when the prediction is good the codes are
almost all zeros, and differencing zeros and ones adds symbols. Neither form always wins, so both are priced.

The differences of a candidate node are not defined by the node alone: its first value needs a neighbour outside the patch,
which belongs to another leaf of an unknown tessellation. `differenced` therefore builds, for every tree depth $`d`$ and
level $`l`$, a full array of codes: each cell holds the codes of the deepest candidate node of depth at most $`d`$ that holds it,
and, where no such node exists, of the shallowest deeper one. It differences that array once and reads the values of the
nodes of depth $`d`$ back. The prices are therefore estimates of what the differences of a mixed tessellation will cost.

## 6. Optimal tree pruning

Let $`\chi(n) = 1`$ if $`n`$ is a decision node (one flag) and 0 otherwise. The optimal cost of the subtree of $`n`$ is
```math
J^*(n) = \chi(n) + \min\Big( \min_l J_{\rm leaf}(n,l),\ J_{\rm split}(n) \Big),\qquad J_{\rm split}(n) = \sum_{c \in \operatorname{children}(n)} J^*(c), \tag{4}
```
with $`J_{\rm leaf} = \infty`$ for nodes that must be split and $`J_{\rm split} = \infty`$ for nodes that cannot be split. A tie keeps the
leaf. `prune` evaluates (4) bottom-up in one pass and returns the leaves, their levels and the per-node costs; it
is the exact minimum of the total over all tessellations of the candidate tree (the test compares it with an exhaustive
search on a quad 64 x 64 tree and a k-d tree of 4096 points). It is the generalized BFOS pruning of a coding tree
(reference 21): a split is kept only when the children together cost less than the parent as one unit.

**Two iterations.** The costs (3) depend on the stream models, which depend on the tessellation. `optimize` therefore
runs twice: model 0 counts every candidate node at every allowed level; model 1 counts the streams of the first pruning;
the second pruning gives the tessellation that is coded. `iterations` (default 2) sets this.

**Two pricings.** Under `adaptive` every tree is pruned twice, with the node residual costs of the codes and of their
differences, each with its own two iterations. The network runs once for both; a tessellation chosen by both is coded once.

**What the pruning minimizes, and the guard.** The pruning is exact for the estimate (3) under the models of the iteration, not for
the coded bits: the streams are coded with their own static tables, whose cost and the tree flags differ from the
add-one estimate, the models are fitted to the first pruning, and the estimate prices the residual under **one** table
while the coder may use several classes (section 8.1). A fixed tree has no decision node, no tree flag and
one patch scale, so on a field with one localized feature (a narrow bump on a flat background) the estimate can favour a
tessellation that codes more bits than the single patch of 64 does. The parameter `tree_guard` (default true) removes
the gap by construction. With `adapt_tree`, `encode` also codes the field with each fixed tree of the patch range
$`\mathcal S = \{p_{\min}, 2p_{\min}, \dots, p_{\max}\}`$ on grids and latitude-longitude grids, and
$`\{l_{\min}, 2 l_{\min}, \dots\}`$ up to $`l_{\max}`$, with $`l_{\max}`$ itself when the doubling skips it, on meshes and point
clouds, and returns the description with the fewest payload bits. Each fixed candidate is what the codec of the same
weights with `adapt_tree=False` and `fixed_patch=s` writes: its own candidate tree, per-node pass, level choice and
header, each priced both ways under `adaptive`. A tie keeps the pruned tree priced on codes, then the pruned tree priced on
differences, then the smaller patch.

*Claim.* Let $`B(d)`$ be the payload bits of a description $`d`$ and $`d_s`$ the description of the fixed codec with patch $`s`$.
The guarded description $`d^\star`$ satisfies $`B(d^\star) = \min\big(B(d_{\rm pruned}), \min_{s \in \mathcal S} B(d_s)\big)`$, so
$`B(d^\star) \le B(d_s)`$ for every $`s \in \mathcal S`$ and $`B(d^\star) \le B(d_{\rm pruned})`$. *Proof by construction.* The
candidate set contains $`d_{\rm pruned}`$ and every $`d_s`$, each produced by the code path the standalone codec runs, and
the encoder returns an element of the set of least $`B`$; a minimum over a finite set is at most each of its elements. The
kept $`d_s`$ is the very object the fixed codec returns, so it is byte-identical to it, decodes within the bound and carries
the prefix bounds of that codec. The claim is about the fixed trees of the range only, not about every tessellation:
the pruned tree is still the minimum of the estimate over all tessellations of the candidate tree.
Since every candidate's residual is written in its cheapest form, the plain one among them, the adaptive description is
never larger than the plain one of the same field. A header written with
a kept fixed tree states `adapt_tree: false` and its `fixed_patch`, which the decoder reads; a header without
`tree_guard` decodes as before, and `tree_guard=false` writes the header and the bytes of the releases before the guard.

*Cost.* The encoder runs the pass of Section 5 over the candidate nodes of $`1 + |\mathcal S|`$ trees instead of one (five
trees on a grid with $`p_{\min}=8`$, $`p_{\max}=64`$, six on a mesh with $`l_{\min}=64`$, $`l_{\max}=1024`$); the decoder is
unchanged. Where the encode time matters, `tree_guard=False` restores the single pass. On the untrained fixture codec at
$`64 \times 64`$ (eps $`10^{-2}`$ and $`10^{-3}`$ of the range, `tests/learned/test_tree_guard.py`, which codes the residual
`plain`) the payload bits are:

| Field | eps | Pruned | Fixed 8, 16, 32, 64 | Guarded (kept) |
|---|---|---|---|---|
| Localized bump | 1e-2 | 5288 | 4944, 5008, 5576, 2736 | 2736 (fixed 64) |
| Localized bump | 1e-3 | 8528 | 8592, 8320, 7320, 4216 | 4216 (fixed 64) |
| Smooth one-scale | 1e-2 | 21840 | 21816, 24904, 27680, 28824 | 21816 (fixed 8) |
| Smooth one-scale | 1e-3 | 39856 | 39832, 46176, 51984, 54448 | 39832 (fixed 8) |
| Two scales | 1e-2 | 20952 | 21440, 22848, 23208, 23048 | 20952 (pruned) |
| Two scales | 1e-3 | 41160 | 41208, 42072, 41824, 41288 | 41160 (pruned) |

In a wrapper over a trained tessellation (`tesela`, `certified`, `restore` and the other wrappers that hold a base
instance) the base encode goes through the guard, and the header's `base_params` record the tree the encoder kept, so that
the decoder rebuilds the base with it (`recording_base`; releases before 0.01.004 recorded it only for `tesela`, and
`certified` and `restore` refused to encode when the guard kept a fixed tree). The record of `encode_with_record` gains the key `guard`
(`kept`, `patch`, and the `candidates` with their payload bits and, under `adaptive`, the pricing `priced_on`); the other fields describe the pruned candidate, while
`actual_bits` and `actual_by_stream` are those of the description returned.

**Ablations** are encode-time switches: `adapt_tree=False` with `fixed_patch` (a fixed tiling), `adapt_levels=False` with
`fixed_levels` (a fixed number of stages per patch). They, and `tree_guard`, are not part of the network state.

## 7. Certified prefixes

For a patch with $`l_n`$ stages and for each prefix $`r = 0..l_n`$, the encoder computes the actual error of the very prediction
the decoder will rebuild and stores its bound index:
```math
j_n^{(r)} = \text{bound\_index}\Big(\max_{i \in n}|u_i - p^{(r)}_i| + \delta_{\rm pre},\ \varepsilon\Big),\qquad \delta_{\rm pre} = 10^{-6}\,(\max u - \min u) \tag{5}
```
where $`\delta_{\rm pre}`$ covers another machine's rounding of the network decode (`PREFIX_DELTA_REL`). In double
precision, the default, that rounding is that of float64, far inside the margin. In single precision
(descriptions of earlier releases) it reaches $`1.2\times10^{-5}`$ of the value range on trained models
([issue 53](https://github.com/fsantibanezleal/CAOS_Teselado/issues/53)), more than the margin: there the certified
prefix bounds are those of the machine that wrote the description. These indices form the `bounds`
stream. Because $`B(j_n^{(r)}) \ge \max_i |u_i - p^{(r)}_i| + \delta_{\rm pre}`$, a field decoded from the first $`r`$ stages of the
symbols has every value within $`B(j_n^{(r)})`$ of the source (a patch with fewer than $`r`$ stages uses its own last prefix).

The description header lists progressive **prefixes** (level, number of leading streams, their payload bits, and a bound).
The bound of level $`q`$ is the maximum over patches of $`B(j)`$ of the prefix, then a suffix maximum is taken so that bounds do
not increase with the level. The container check enforces this (prefix levels increase; stream counts and bits do not
decrease; bounds do not increase). `Description.truncate(n)` keeps the first $`n`$ streams and the prefixes they cover;
`TessellationCodec.decode_prefix(description, domain, level)` decodes it; `prefix_bounds` returns the certified bound of every
value; `inspect` returns the leaves, quantizers, means, gains, bounds and the ideal bits of every stream for visualization.

For `tesela` the prefix decode is the base's prediction, without recovery (`CertifiedCodec.decode_prefix`). Under the
offsets the `offsets` stream is last, so the base's prefixes are unchanged; under the projection an `anchor` stream leads,
so each prefix needs one stream more and its bits grow by the anchor's.

A coarse reading with a stated error is established for error-bounded compressors: bit planes of a multilevel decomposition
read under successive bounds (reference 48) and that control carried to derived quantities (reference 50), a sum of
components over any error-bounded compressor (reference 49), and a proven bound on the bit planes not loaded (reference 51).
There the statement is one number for the field and what is cut is the precision of coefficients or residuals. Here the cut is
in the learned symbols of a tiling and the bound is measured and stored for every leaf, so it also says where the coarse field
is good; no claim is made that these prefixes cost fewer bits than those compressors at the same error.

With the adaptive residual most trees measured store no quantizer (section 9.1). Such a description has no `symbols.q`
stream and one prefix, whose prediction is the patch means alone. To keep symbols, and so prefixes, encode with
`residual_coding="plain"` or with `adapt_levels=False` and `fixed_levels`.

## 8. Streams

In this order: `tree` (raw, pre-order flags of the decision nodes, padded to a byte), `levels`, `means` (differences of the
mean index to the previous leaf), `gains`, `bounds`, `symbols.q0` to `symbols.q3` (six digits per leaf with $`l_n \gt q`$),
`residual`, `escapes`. The `symbols.q<k>` streams exist only up to the deepest level any leaf uses; a field on which the
adaptive choice stores no quantizer has no symbol stream and one prefix. The `residual` stream is `ans-static` (one table,
the plain form) or `ans-classes`, which names how it is coded ([byte layout](container.md#the-classed-residual-ans-classes)).

### 8.1 The residual in classes

The spread of the residual symbols changes across a field, and one static table cannot follow it. With classes, a few
tables are sent and a tree over the array (binary in 1-D, quad in 2-D, oct in 3-D; cells of 16 to 1024 values, 4 to 64 and
4 to 32 a side) names the table of every leaf. The object to minimize is the total

```math
\text{bits} = \text{bits of the map (split flags and leaf classes)} + \sum_{c=1}^{C} \text{bits of the symbols of class } c .
```

With the tables $`P_c`$ and the class frequencies $`\pi_c`$ fixed, the exact minimum over trees and classes is a bottom-up pass:

```math
J(n) = \min_c \Big(\sum_{i\in n} -\log_2 P_c(x_i) - \log_2 \pi_c\Big) \ \ \text{at the finest cells},\qquad J(n) = 1 + \min\Big(\min_c(\cdot),\ \sum_{\text{children}} J\Big) \ \ \text{above them},
```

the 1 being the flag of the node. The encoder **alternates** this pruning with the re-estimation of every $`P_c`$ from the
symbols assigned to it and of $`\pi_c`$ from the leaves, up to eight rounds, stopping when no cell changes class. The costs are
fixed-point integers over symbols clipped to -40..40, so the search is deterministic. It starts from the nodes of the
second or of the fourth level classed by the quantiles of their mean magnitude, and tries $`C = 2, 4, 8`$. The alternation
can only stop at a point it cannot improve itself: it is a local search, with no guarantee of the global minimum of the
total, which is why several starts and class counts are tried and the **real bytes** decide. The candidates are the codes or
their differences, each with one table or with classes, and the plain form is always among them, so the adaptive payload is
never longer than the plain one.

The figure shows rows 16 to 79 and columns 160 to 223 of the sample `val-22-00050`, coded by Lorenzo's differences of the
codes at $`\varepsilon`$ equal to $`10^{-3}`$ of the range of the whole field: one table takes 1350 bytes; the header and the map take
32 and the two classes 1118, 1150 bytes in all (0.85), with 49 leaves. 2960 values are in the class of small symbols
(24 bytes) and 1136 in the other (1094 bytes).

## 9. Measured behaviour

Measured by the authors with release 0.01.003 unless the row says otherwise. These rows describe the plain coding of the
residual (and, for `tesela`, the projection); the command below asks for both.

| Quantity | Value | Source |
|---|---|---|
| Estimated against actual coded bits of the pruned tree, 128 x 384 synthetic field, eps 1e-3 of the range, 300 CPU training steps | 336643 estimated, 345568 actual (0.974); the guard kept the pruned tree | command below |
| Certified over measured bound, every patch at three quantizers, four held-out 37 x 34 synthetic fields, tiny network (250 steps) | median 1.0374, max 1.0896 (the test limit on the median is 1.25) | `tests/learned/test_tessellation.py`, `test_prefix_bounds_hold_and_are_tight` |
| Payload bits against the best fixed tiling and level count, 128 x 128 field with sharp fronts (test seed 20), eps 1e-3 of the range | 88712 against 88712 (patch 8, no quantizer), ratio 1.0000 (the test limit is 1.01) | `tests/learned/test_tessellation.py`, `test_pruning_minimizes_coded_bits` |
| Bits per value after 300 CPU training steps on 32 synthetic fields, held-out 128 x 384 field, eps 1e-3 of the range | tessellation 7.031, `set-field` at patch 16 7.810 (ratio 0.900); both networks sit at the patch means (validation relative L2 0.5185 against 0.5183, and 0.3654 against 0.3654) | command below |
| Encode of `tessellation` with an untrained network, 128 x 384 | 3.4 to 4.8 s; 1.9 to 2.5 s with `tree_guard=False`; decode under 0.1 s | command below |
| Encode of `tesela` with the projection (12 trials: six box shares, with and without the anchor) and an untrained network, 128 x 384 | 42 to 55 s; 21 to 34 s with `tree_guard=False`; 3.2 to 4.4 s with `beta=0.05`, `anchor="none"`; decode under 0.1 s | command below |
| Encode of `tesela` with the offsets over the trained tessellation, first validation field of 18 case and bound pairs, release 0.01.004 | 0.8 to 6.0 s (one base encode, no trials) | measured by the authors |
| Peak CUDA memory of `tessellation`, default configuration, training | about 420 MiB (release 0.01.000, RTX 4070 Laptop) | [pull request 7](https://github.com/fsantibanezleal/CAOS_Teselado/pull/7) |
| Real fields, GPU training (400 training fields, 4000 steps, turbulent radiative layer), release 0.01.000 | `tessellation` validation relative L2 0.2228 against a patch-mean reference of 0.2504 (11.0 percent below, averaged over prefix depths), three quantizer levels stored; step time 89 ms on a shared GPU; both curves still fell at 4000 steps | measured by the authors with release 0.01.000; the training of this codec has not changed since ([training.md](training.md), the training fingerprint) |
| The same case, one validation field at eps 1e-3 of the range, release 0.01.000 | `tessellation` 1.516 bits per value, `set-field` 2.618 (ratio 0.58), both within the bound. The `set-field` model used the input scale that release 0.01.003 replaced, so the ratio does not describe the current `set-field` | measured by the authors with release 0.01.000 |

The times were taken on an i9-14900HX under Windows 11 with torch 2.16.0 on CPU and 8 torch threads, on a machine
shared with other work (two runs, 2026-12-24). The command runs from the repository root with `.` and `tests/learned` on
`PYTHONPATH` and the `learned` extra installed, in under three minutes on that machine:

```python
import time
import numpy as np
import teselado.learned
from learned_cases import field_on                      # tests/learned/learned_cases.py
from teselado.codecs import get
from teselado.domain import Domain
from teselado.learned import TeselaCodec

domain = Domain.grid((128, 384))
x = field_on(domain, seed=39)
eps = 1e-3 * float(x.max() - x.min())
tau = 0.01 * eps * 16 * 16
train = [field_on(domain, seed=s) for s in range(32)]

# estimate and rate after a short training
plain = get("tessellation", residual_coding="plain")
for name, codec in (("tessellation", plain), ("set-field", get("set-field", patch=16))):
    codec.fit(train, domain, steps=300, batch=16, seed=0)
    d = codec.encode(x, domain, eps)
    r = codec.training_record
    print(name, "bits per value", round(d.bpv, 3), "val_rel_l2", r["val_rel_l2"], "patch means", r["val_rel_l2_mean"])
    if name == "tessellation":
        _, rec = codec.encode_with_record(x, domain, eps)
        print("estimated", rec["estimate_bits"], "actual", rec["actual_bits"], "kept", rec["guard"]["kept"])

# encode and decode times with an untrained network
def timed(codec, **kwargs):
    t0 = time.perf_counter()
    d = codec.encode(x, domain, eps, **kwargs)
    t1 = time.perf_counter()
    codec.decode(d, domain)
    print(codec.id, "encode %.2f s, decode %.3f s" % (t1 - t0, time.perf_counter() - t1))

for guard in (True, False):
    base = get("tessellation", tree_guard=guard, residual_coding="plain")
    base = base.init_untrained(float(x.min()), float(x.max()), seed=0)
    timed(base)
    timed(TeselaCodec.with_base(base, mechanism="projection"), tau=tau)
    if guard:
        timed(TeselaCodec.with_base(base, beta=0.05, anchor="none"), tau=tau)
```

**A limit of short training.** After a few hundred CPU steps on synthetic fields the network barely beats the patch mean
(the rows above; the same was seen with release 0.01.000, where higher learning rates collapsed training to the mean), so
the adaptive choice stores no quantizers and the gain comes from the adaptive tree and the means alone. The longer GPU
training on real fields (table above) beats the patch means. Whether the learned part pays on a case is therefore read from
the training record (`val_rel_l2` against `val_rel_l2_mean`, see [training.md](training.md)), not assumed.

### 9.1 The residual, the learned symbols and the guard, release 0.01.004

Measured by the authors with release 0.01.004, trained models, 4 validation fields a case, median payload bits over those of
plain `lorenzo` at the same bound (fractions of the range). `set-field` is the best of its three patch sizes. The last column
counts the descriptions that keep at least one learned quantizer level. Every value is within the bound (checked by decode).
No integral is asked here. The fields are those at the positions `linspace(L // 8, L - 1, 4)`, rounded down, of the list of
the L validation fields of each case, in the order of the split manifests of the product
(`data/splits/` of [CAOS_Tesela](https://github.com/fsantibanezleal/CAOS_Tesela)).

| Case | eps | `lorenzo` adaptive | `tessellation` adaptive | `tessellation` plain | `set-field` adaptive | `set-field` plain | trees with a learned symbol, adaptive / plain |
|---|---|---|---|---|---|---|---|
| shallow water | 1e-2 | 0.750 | 0.764 | 1.908 | 2.365 | 2.714 | 0/4, 4/4 |
| shallow water | 1e-3 | 0.738 | 0.746 | 2.233 | 1.547 | 2.026 | 0/4, 4/4 |
| shallow water | 1e-4 | 0.750 | 0.754 | 1.637 | 1.232 | 1.571 | 0/4, 1/4 |
| radiative layer | 1e-2 | 0.659 | 0.683 | 1.921 | 2.407 | 2.996 | 1/4, 4/4 |
| radiative layer | 1e-3 | 0.721 | 0.731 | 1.684 | 1.450 | 1.979 | 3/4, 4/4 |
| radiative layer | 1e-4 | 0.757 | 0.762 | 1.580 | 1.286 | 1.810 | 0/4, 4/4 |
| Darcy flow | 1e-2 | 0.975 | 1.015 | 1.455 | 1.092 | 2.166 | 0/4, 4/4 |
| Darcy flow | 1e-3 | 0.963 | 0.981 | 1.915 | 1.463 | 2.101 | 0/4, 4/4 |
| Darcy flow | 1e-4 | 0.866 | 0.881 | 2.906 | 1.849 | 2.606 | 0/4, 4/4 |
| cavity | 1e-2 | 0.996 | 0.832 | 1.165 | 2.483 | 2.824 | 2/4, 4/4 |
| cavity | 1e-3 | 0.945 | 0.961 | 1.942 | 2.033 | 2.183 | 0/4, 4/4 |
| cavity | 1e-4 | 0.926 | 0.935 | 1.723 | 1.304 | 1.449 | 0/4, 4/4 |
| diffusion-reaction | 1e-2 | 0.994 | 1.013 | 1.839 | 1.772 | 2.700 | 0/4, 4/4 |
| diffusion-reaction | 1e-3 | 1.000 | 1.011 | 2.036 | 1.419 | 1.867 | 0/4, 4/4 |
| diffusion-reaction | 1e-4 | 0.792 | 0.798 | 2.013 | 1.459 | 1.887 | 0/4, 4/4 |
| ERA5 2 m temperature | 1e-2 | 1.000 | 1.026 | 1.288 | 1.142 | 1.444 | 1/4, 4/4 |
| ERA5 2 m temperature | 1e-3 | 1.000 | 1.007 | 1.184 | 0.961 | 1.126 | 2/4, 4/4 |
| ERA5 2 m temperature | 1e-4 | 1.000 | 1.006 | 1.185 | 0.949 | 1.082 | 1/4, 4/4 |

**The finding.** At these bounds the learned symbols rarely pay for themselves: with the adaptive residual 10 of the 72
descriptions keep a learned symbol (69 of 72 with the plain one). Most of the gain comes from the coding of the residual:
`lorenzo` adaptive already takes 0.66 to 1.00 of the bits of plain `lorenzo`, and the adaptive tessellation is 0.836 to
1.041 times `lorenzo` adaptive on the same case and bound (below 1 only on the cavity at 1e-2). The plain
tessellation takes 1.165 to 2.906 times the bits of plain `lorenzo`; with the adaptive residual it takes 0.683 to 1.026.
`set-field` adaptive falls below plain `lorenzo` only on ERA5 at 1e-3 and 1e-4 (0.961, 0.949).

**The guard under the adaptive residual.** It kept one uniform tiling in 70 of the 72 fields measured (33 of 72 with the
plain residual). The node prices of section 5 assume one table a stream and the coder uses classes, so the tree the estimate
prefers is often not the cheapest one once coded. For prefixes this means that a description without symbols has only its
patch means to show in them (section 7); `residual_coding="plain"` or `fixed_levels` keeps symbols.

Encoding takes longer under `adaptive`: 1.26 to 11.92 s a field against 0.96 to 8.76 s for the tessellation on these cases,
on a shared machine.

## 10. Related work of the residual classes

Choosing, per leaf of a tree pruned on coded bits, one of several static entropy models fitted to the field itself is known
from minimum-rate-predictor image coding; we apply it to the residual integers of an error-bounded compressor of
scientific fields, on grids and on mesh point orders, where we know of no published use.

| Work | What it does | What separates it |
|---|---|---|
| Matsuda's minimum rate predictors (reference 41) | For lossless 8-bit images: a class per quadtree leaf chosen on coded bits, split kept when cheaper, classes re-fitted in an alternation | A class there is mostly a linear predictor with its context thresholds; here it is a static model of the integers of one fixed predictor. Their setting is lossless images, ours error-bounded floating-point fields, with octrees and binary trees over a mesh order |
| Chou, Lookabaugh and Gray (references 42, 43) | Pruning a tree under a rate cost, and clustering with an entropy constraint | The general tools that both the tessellation pruning and the class search apply |
| CliZ (reference 44) | Two Huffman trees and a map over horizontal positions for climate fields | Classes by a frequency threshold, not by coded bits; a fixed map rather than a tree |
| WebP lossless (reference 45) and context maps | A tile map picks one of several shared prefix codes | A fixed tile grid, no pruning |
| Causal contexts, as in CALIC (reference 46) | The model of each value is chosen from already decoded neighbours, so nothing is sent | The alternative without a map: it decodes value by value and gives no map of where the statistics change |
| Zhu, Ranka and Rangarajan (reference 47) | Differences of the quantized residual of a learned compressor before entropy coding, under a block error target | The operation of section 5.1, there under a block norm, not a pointwise bound |

Sources: `teselado/tessellate.py`, `teselado/learned/tessellation.py` and `teselado/residual_coding.py` (module, class and
function docstrings), `tests/learned/test_tessellation.py`, `tests/learned/test_tessellation_residual.py`,
`tests/learned/test_tree_guard.py`, `tests/core/test_residual_coding.py`, `tests/learned/learned_cases.py`, pull requests
[7](https://github.com/fsantibanezleal/CAOS_Teselado/pull/7) and [25](https://github.com/fsantibanezleal/CAOS_Teselado/pull/25),
[references.md](references.md).
