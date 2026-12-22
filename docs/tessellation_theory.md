# Bound-targeted tessellation: theory

The `tessellation` codec chooses, for every field, which tiling of the domain to code and how many symbol levels each
patch stores, from the **actual coded bits** under the pointwise bound, and it records for every patch and every prefix of
its symbols a certified bound on the error of that prefix. The `tesela` codec puts the certified conservative recovery
([certified_recovery_theory.md](certified_recovery_theory.md)) on top of it. The decision logic is in
`teselado/tessellate.py` (torch-free); the network that produces the bits is in `teselado/learned/tessellation.py`.

## 1. What is chosen and why the rate alone is the cost

A fixed patch size spends the same symbols on a smooth region and on a front. The tessellation codec lets each region of
the domain be one large patch or four (or two, on a k-d tree) smaller ones, and lets each patch store 0 to 4 residual
quantizer levels. The pointwise bound is held by an error-bounded residual after the prediction (the same final step as
every patch codec, `code_residual`: the residual $u - p$ is dual-quantized at $\varepsilon$). Distortion is therefore
fixed at the bound and the only quantity to minimize is the number of coded bits. The Lagrangian of rate-distortion
optimization, $J = D + \lambda R$ (Sullivan and Wiegand 1998, reference 21), reduces to $J = R$ here.

## 2. Candidate trees

* **`quad`** on grids and latitude-longitude grids: the quadtree of `RegionTree` over the index space. A node of side
  $s > p_{\max}$ is always split, a node of side $s \le p_{\min}$ is always a leaf. Nodes with $p_{\min} < s \le p_{\max}$
  are *decision nodes* and carry one flag in the `tree` stream. Defaults $p_{\max} = 64$, $p_{\min} = 8$. Nodes are
  indexed by Morton keys (reference 22).
* **`kd`** on meshes and point clouds: the deterministic median-split `KdTree` (median on the widest axis, stable, ties by
  index). A node of more than $l_{\max}$ points is always split, one of at most $l_{\min}$ points is always a leaf.
  Defaults $l_{\max} = 1024$, $l_{\min} = 64$.

Node ids are pre-order indices, so the flag stream is the pre-order traversal restricted to decision nodes.

## 3. Per-patch normalization and the bound grid

For a patch (a node $n$ with values $u_i$, $i \in n$) the encoder computes

$$i_m = \operatorname{rint}\!\left(\frac{\bar u_n}{2\varepsilon}\right),\quad \hat m = 2\varepsilon\, i_m,\quad g = \max_i |u_i - \hat m|,$$
$$j_g = \begin{cases} 0 & g \le \varepsilon \\ \min\!\big(255,\ \lceil 8\log_2 (g/\varepsilon)\rceil\big) & \text{otherwise}\end{cases},\qquad \hat g = \varepsilon\, 2^{j_g/8}\ (\hat g = 1 \text{ if } j_g = 0),\qquad y_i = \frac{u_i - \hat m}{\hat g}.$$

Here $\bar u_n$ is the patch mean, $\hat m$ its quantized value on the grid of width $2\varepsilon$, $g$ the largest deviation from
it, and $\hat g$ the gain rounded **up** on a logarithmic grid, so $|y_i| \le 1$. The bound grid is
$$B(j) = \varepsilon\, 2^{j/8},\quad j = 0, \dots, 255,\qquad \text{bound\_index}(e) = \min\{j : B(j) \ge e\} \tag{1}$$
(`bound_value`, `bound_index`; an error index above 255 means $\varepsilon$ is too fine for the grid and the encoder raises).
Storing a bound index costs one symbol per patch and prefix, about one byte at most, instead of a float.

## 4. The network and the prefixes

The network `ResidualSetField` takes a patch as a **set** of points (the coordinates mapped to $[-1,1]^2$ of the patch's
bounding box, and the value $y$):

1. A set encoder: Fourier features of the coordinates concatenated with the value (references 17), a 3-layer MLP, masked
   mean pooling and a layer norm, then a linear head to $z \in \mathbb{R}^6$. The patch scale
   $s = (\log_2 n - 6)/6$ ($n$ points in the patch) is concatenated to the pooled vector before the head.
2. A residual finite scalar quantizer with $Q = 4$ stages and levels $(8,8,8,5,5,5)$ (references 14 and 15): stage $r$
   quantizes what the earlier stages left, giving $\hat z_r$ and a digit per dimension; the prefix latent after $r$ stages is
   $\hat z^{(r)} = \sum_{q \le r} \hat z_q$.
3. A FiLM-conditioned sine decoder (references 18 and 19): three SIREN layers ($\omega_0 = 30$) on Fourier features of the
   coordinate, each layer modulated by a linear map of $[\hat z^{(r)}; s]$.

The prediction with $r$ stages is
$$p^{(r)}_i = \hat m + \hat g\,\operatorname{dec}\big(\hat z^{(r)}, s; x_i\big), \qquad p^{(0)}_i = \hat m \tag{2}$$
and the patch's own prediction is $p^{(l_n)}$ with $l_n \in \{0,\dots,4\}$ the number of stages it stores. The training loss is the sum over every prefix of the
mean squared error of $p^{(r)}$ against $y$ over the unmasked points, $\sum_r \text{MSE}(p^{(r)}, y)$ (`_train_loss`). Every prefix of the symbols therefore decodes to a usable prediction.

## 5. The cost of a leaf

With the symbols of every candidate node and level computed once, `leaf_cost_parts` prices a node $n$ as one leaf with $l$
stages from static models of each stream:
$$J_{\rm leaf}(n,l) = c_{\rm levels}(l) + c_{\rm means}(i_m - i_m^{\rm parent}) + c_{\rm gains}(j_g) + c_{\rm bounds}(j^{(0..l)}) + \sum_{q<l} c_{q}(\text{digits}) + c_{\rm residual}\big(u - p^{(l)}\big) \tag{3}$$
where each $c_\bullet(a) = -\log_2\dfrac{c(a) + 1}{\sum c + |A|}$ is the cost of symbol $a$ under the add-one smoothed counts of its
stream (a symbol outside the alphabet costs $-\log_2 \frac{1}{\sum c + |A| + 1}$), and the residual term is the cost of the
dual-quantized codes of $u - p^{(l)}$ at $\varepsilon$. A leaf with $l = 0$ stores no digits and its gain is canonically 0. The
means are coded as differences to the parent's mean index, the proxy used while the leaf order is not yet known.

## 6. Optimal tree pruning

Let $\chi(n) = 1$ if $n$ is a decision node (one flag) and 0 otherwise. The optimal cost of the subtree of $n$ is
$$J^*(n) = \chi(n) + \min\Big( \min_l J_{\rm leaf}(n,l),\ J_{\rm split}(n) \Big),\qquad J_{\rm split}(n) = \sum_{c \in \operatorname{children}(n)} J^*(c), \tag{4}$$
with $J_{\rm leaf} = \infty$ for nodes that must be split and $J_{\rm split} = \infty$ for nodes that cannot be split. A tie keeps the
leaf. `prune` evaluates (4) bottom-up in one pass and returns the leaves, their levels and the per-node costs; it
is the exact minimum of the total over all tessellations of the candidate tree (the test compares it with an exhaustive
search on a quad 64 x 64 tree and a k-d tree of 4096 points). It is the generalized BFOS pruning of a coding tree
(reference 21): a split is kept only when the children together cost less than the parent as one unit.

**Two iterations.** The costs (3) depend on the stream models, which depend on the tessellation. `optimize` therefore
runs twice: model 0 counts every candidate node at every allowed level; model 1 counts the streams of the first pruning;
the second pruning gives the tessellation that is coded. `iterations` (default 2) sets this.

**Ablations** are encode-time switches: `adapt_tree=False` with `fixed_patch` (a fixed tiling), `adapt_levels=False` with
`fixed_levels` (a fixed number of stages per patch). They are not part of the network state.

## 7. Certified prefixes

For a patch with $l_n$ stages and for each prefix $r = 0..l_n$, the encoder computes the actual error of the very prediction
the decoder will rebuild and stores its bound index:
$$j_n^{(r)} = \text{bound\_index}\Big(\max_{i \in n}|u_i - p^{(r)}_i| + \delta_{\rm pre},\ \varepsilon\Big),\qquad \delta_{\rm pre} = 10^{-6}\,(\max u - \min u) \tag{5}$$
where $\delta_{\rm pre}$ covers another machine's rounding of the network decode (finding F18). These indices form the `bounds`
stream. Because $B(j_n^{(r)}) \ge \max_i |u_i - p^{(r)}_i| + \delta_{\rm pre}$, a field decoded from the first $r$ stages of the
symbols has every value within $B(j_n^{(r)})$ of the source (a patch with fewer than $r$ stages uses its own last prefix).

The description header lists progressive **prefixes** (level, number of leading streams, their payload bits, and a bound).
The bound of level $q$ is the maximum over patches of $B(j)$ of the prefix, then a suffix maximum is taken so that bounds do
not increase with the level. The container check enforces this (prefix levels increase; stream counts and bits do not
decrease; bounds do not increase). `Description.truncate(n)` keeps the first $n$ streams and the prefixes they cover;
`TessellationCodec.decode_prefix(description, domain, level)` decodes it; `prefix_bounds` returns the certified bound of every
value; `inspect` returns the leaves, quantizers, means, gains, bounds and the ideal bits of every stream for visualization.

For `tesela` the prefix decode is the base's prediction plus the anchor field, without projection and without refinement
(`CertifiedCodec.decode_prefix`); the anchor stream leads, so each prefix needs one stream more and its bits grow by the
anchor's.

## 8. Streams

In this order: `tree` (raw, pre-order flags of the decision nodes, padded to a byte), `levels`, `means` (differences of the
mean index to the previous leaf), `gains`, `bounds`, `symbols.q0` to `symbols.q3` (six digits per leaf with $l_n > q$),
`residual`, `escapes`. The `symbols.q<k>` streams exist only up to the deepest level any leaf uses; a field on which the
adaptive choice stores no quantizer has no symbol stream and one prefix.

## 9. Measured behaviour (engine-tessellation-2026-12-18, finding F21 and F23)

| Quantity | Value | Source |
|---|---|---|
| Estimated against actual coded bits, 128 x 384 synthetic field, eps 1e-3 of the range | 231438.8 estimated, 231968 actual (0.998); on a 128 x 128 uneven field 0.923 (82009 / 88848) | engine-tessellation D5, 2026-12-18 |
| Certified over measured bound, three forced prefixes, 128 x 384 | 1.0781, 1.0809, 1.085 (median 1.0809, max 1.085); unit tests median 1.0374, max 1.0896 (limit 1.25) | engine-tessellation D5 |
| Adaptive tiling against the best fixed tiling (test seed 20) | 88848 against 88712 bits (1.0015) | engine-tessellation D5 |
| Bits per value, tiny training (300 steps, CPU), 128 x 384 synthetic field | tessellation 4.719, set-field 5.721 (0.825) | engine-tessellation, Production path |
| Encode of `tessellation` 2.94 s, of `tesela` (auto anchor and auto beta run the base several times) | 25.61 s on 128 x 384, above the 20 s target; decode 0.04 s and 0.06 s | engine-tessellation D5; finding F21 |
| Peak CUDA memory of `tessellation` | 419.8 MiB | engine-tessellation D5 |
| Real fields, GPU training (400 train fields, 4000 steps, turbulent radiative layer) | set-field validation relative L2 0.1795 against a patch-mean reference of 0.2185 (17.9 percent below); tessellation 0.2228 against 0.2504 (11.0 percent below, averaged over prefix depths), three quantizer levels stored | finding F23, probe network-vs-mean, 2026-12-18 |
| The same case, one validation field at eps 1e-3 of the range | tessellation 1.516 bits per value, set-field 2.618 (0.58), both within the bound | finding F23 |
| Step times on the shared GPU | 27 ms (set-field), 89 ms (tessellation) | finding F23 |

**A limit the sources state.** After 300 to 600 CPU steps on synthetic fields the network barely beat the patch mean
(validation relative L2 about 0.73 against 0.728, finding F21), so the adaptive choice stored no quantizers and the gain
came from the adaptive tree and the means alone; higher learning rates collapsed training to the mean. The longer GPU
training on real fields (F23) beats the patch means. Whether the learned part pays on a case is therefore read from the
training record (`val_rel_l2` against `val_rel_l2_mean`, see [training.md](training.md)), not assumed.

Sources: `teselado/tessellate.py` and `teselado/learned/tessellation.py` (module, class and function docstrings), the unit
report engine-tessellation-2026-12-18, findings F18, F21, F23, and the product design document (method statement of the
tessellation with certified prefixes).
