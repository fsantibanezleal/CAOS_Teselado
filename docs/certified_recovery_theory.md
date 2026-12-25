# Certified conservative recovery: theory

The `certified` codec keeps two properties of a reduced field at once, on any error-bounded base codec and on every
decoder platform whose arithmetic differs from the encoder's by at most a declared tolerance:

1. a pointwise bound, $`|\hat u_i - u_i| \le \varepsilon`$ for every value $`i`$;
2. the weighted integral of every region $`P_k`$, $`\left|\sum_{i \in P_k} w_i(\hat u_i - u_i)\right| \le \tau`$.

It holds the second property by one of two mechanisms. Where the base codec ends in a uniform quantizer of a residual, it
chooses the **offset** of that quantizer region by region (sections 2 to 4). Elsewhere it **projects** the decoded field
inside a box (section 6). The module is `teselado/certify.py` with the offsets in `teselado/offsets.py`.

![One region: the summed error against the offset of the quantizer](svg/certified_offsets.svg)

The field of the figure is a 64 x 64 crop of a turbulent radiative layer density field (The Well, Ohana et al. 2024,
CC BY 4.0); its region and its numbers are described in section 2.

## 1. The problem

Let $`u \in \mathbb{R}^N`$ be the field, $`w_i \gt 0`$ the quadrature weights of the domain, $`P_1, \dots, P_R`$ a partition of the
values into regions and $`W_k = \sum_{i \in P_k} w_i`$ the weight of region $`k`$. A base codec that returns values within
$`\varepsilon`$ of $`u`$ says nothing about $`\sum_{i\in P_k} w_i(\hat u_i - u_i)`$, which can be as large as $`\varepsilon W_k`$. The tolerance
$`\tau`$ used here, about $`0.01\,\varepsilon W_k`$, is a hundredth of that. Two direct remedies lose something:

* **Project the decoded field** onto the integral constraints (the equality-constrained least squares correction, a uniform
  shift of $`r/W_k`$ for a region whose integral is off by $`r`$). The integrals are restored and the shift of a single value is
  not bounded, so the pointwise bound is lost. The package implements it as `lsq-projection`; in
  `test_lsq_projection_keeps_integrals_and_loses_the_pointwise_bound` (in `tests/certify/test_baselines.py`) the maximum error
  on the constructed field is above 1.5 times $`\varepsilon`$ (the test asserts that) while the integrals stay within $`\tau`$.
* **Tighten the pointwise bound** until the integrals follow: every value within $`\varepsilon'`$ gives a region integral within
  $`\varepsilon' W_k`$, so $`\varepsilon' = \min(\varepsilon, (\tau - \delta W_{\max}) / W_{\max})`$. The package implements it as
  `tightened-bound`. The price is the rate of the finer bound: on the 64 x 64 smooth test field of
  `test_tightened_bound_keeps_both_and_costs_more_than_certified` (same file; eps 1e-3 of the range,
  $`\tau = 0.01\,\varepsilon W`$, block 8) it needs 67496 payload bits against 17744 for `certified` (release 0.01.004; 18448 with
  the projection of release 0.01.003).

Published methods keep both properties in other ways (section 9).

## 2. The idea

Rounding every value of a region up or down is decided by where the grid of the quantizer sits. Sliding that grid by a
fraction of a step changes the summed error of the region by small upward ramps (every value that keeps its grid line
moves with the grid) and by downward jumps (a value whose nearest line changes swaps an error of about $`+s/2`$ for one of
about $`-s/2`$). The sum averages close to zero over one full period of the grid, and it cannot climb more than a small
amount per slide, so it cannot jump from well below zero to well above it: some position of the grid leaves the sum
close to zero. The decoder needs only that position.

The figure of the introduction shows region 0 (rows 16 to 31, columns 160 to 175 of sample `val-22-00050`) of the crop
(rows 16 to 79, columns 160 to 223) with $`\varepsilon`$ equal to $`10^{-3}`$ of the range of the whole field (0.0952), blocks of
16 x 16 and $`\tau = 0.01\,\varepsilon W`$: the step is $`s = 0.1901`$, the count is $`K = 112`$, 33 of the 112 offsets keep $`|E| \le \tau`$, the
largest $`|E|`$ is $`10.9\,\tau`$, the sum falls 19 times by more than $`\tau`$ and never rises by more than $`1.78\,\tau = Ws/K`$
between consecutive offsets. The encoder takes offset 56, the one of zero shift. The count of 33 is against $`\tau`$; the
encoder asks for the slightly smaller $`\tau'`$ of section 4.1.

## 3. Existence of a conserving offset

Symbols, used on this page: $`u`$ the field, $`p`$ the prediction the base codec has coded, $`r_i = u_i - p_i`$ the residual of a
value, $`s = 2\varepsilon_q`$ the step of the quantizer ($`\varepsilon_q`$ the bound the base runs at), $`o`$ the offset, $`q`$ the integer codes,
$`W`$ the weight of a region, $`T`$ a tolerance on its summed error, $`K`$ the number of offsets.

For a region with weights $`w_i \gt 0`$ of sum $`W`$ define

```math
v_i(o) = s\,\operatorname{rint}\!\left(\frac{r_i - o}{s}\right) + o, \qquad E(o) = \sum_i w_i\,\big(v_i(o) - r_i\big), \tag{1}
```

and the $`K`$ offsets $`o_j = (j - \lfloor K/2 \rfloor)\,s/K`$, $`j = 0, \dots, K-1`$.

### 3.1 Theorem

**If $`K \ge sW/(2T)`$, some $`j`$ has $`|E(o_j)| \le T`$.**

### 3.2 Proof

Write $`e_{ij} = v_i(o_j) - r_i`$. Each $`e_{ij}`$ lies in $`[-s/2, s/2]`$ and is congruent to $`o_j - r_i`$ modulo $`s`$, so
$`e_{i,j+1} \equiv e_{ij} + s/K \pmod s`$ with the index $`j`$ taken modulo $`K`$ (the offset $`o_0 + s`$ rounds on the same lines as
$`o_0`$, and the steps of $`s/K`$ add up to $`s`$ after $`K`$ of them).

*(a) The mean.* The $`K`$ numbers $`e_{ij}`$, $`j = 0..K-1`$, are representatives in $`[-s/2, s/2]`$ of $`K`$ residues equally spaced by
$`s/K`$ modulo $`s`$. Taken in $`[-s/2, s/2)`$ they are $`y_0 + m s/K`$, $`m = 0..K-1`$, with $`y_0 \in [-s/2, -s/2 + s/K)`$, and their mean
$`y_0 + (K-1)s/(2K)`$ lies in $`[-s/(2K), s/(2K))`$. A value exactly on the middle of two lines may be rounded either way
(`rint` breaks ties to even); replacing the representative $`-s/2`$ by $`+s/2`$ (only possible when $`y_0 = -s/2`$) gives a mean of
$`+s/(2K)`$. So $`\big|\tfrac1K\sum_j e_{ij}\big| \le s/(2K)`$, and, summing with the weights, the mean of $`E(o_j)`$ over $`j`$ is at most
$`Ws/(2K) \le T`$ in magnitude. Hence the $`E(o_j)`$ are neither all above $`T`$ nor all below $`-T`$.

*(b) The step.* $`e_{i,j+1} - e_{ij}`$ is congruent to $`s/K`$ modulo $`s`$ and at most $`s`$ in magnitude, so it is $`s/K`$, $`s/K - s`$ or,
only when $`K = 1`$, $`-s`$. It therefore never exceeds $`s/K`$, whatever the tie rounding, and summing with the weights,
$`E(o_{j+1}) - E(o_j) \le Ws/K \le 2T`$ for every $`j`$, cyclically.

*(c) The cycle.* Suppose no $`j`$ has $`|E(o_j)| \le T`$. By (a) some $`E(o_j)`$ is below $`-T`$ and some is above $`T`$. Going round the
cycle from one below $`-T`$, take the first one above $`T`$: the offset before it is not in the band, so it is below $`-T`$. That
step rises by more than $`2T`$, which contradicts (b). $`\qquad\square`$

The argument needs $`K \ge sW/(2T)`$ only as a weak inequality: at $`K = sW/(2T)`$ the mean is at most $`T`$ and the step at most
$`2T`$, and both contradictions are strict.

### 3.3 The constant is tight, and the count

Take a region whose values are all equal to $`r = s/(2K)`$. The errors at the $`K`$ offsets are odd multiples of $`s/(2K)`$,
so $`|E(o_j)| \ge Ws/(2K)`$ for every $`j`$, which is above $`T`$ whenever $`K \lt sW/(2T)`$: with one offset fewer than the theorem
asks, a region without a conserving offset exists (`test_the_count_is_tight` in
`tests/certify/test_offset_functions.py`). The property test `test_a_conserving_offset_exists_for_every_region` of the same
file checks the theorem on 6000 random regions.

With $`s = 2\varepsilon_q`$ and $`T = 0.01\,\varepsilon W`$ the count is $`sW/(2T) = 100\,\varepsilon_q/\varepsilon`$, about 100. The encoder takes
$`K = \lfloor \varepsilon_q W_{\max}/\tau' \rfloor + 1`$ (`offset_count`), which is strictly above the theorem's requirement for $`T = \tau'`$,
the tolerance after the margins of section 4.1. For regions of equal weight and the default decoder tolerance $`\delta`$ it is
102 when $`\varepsilon`$ is $`10^{-2}`$ of the range and 112 when $`\varepsilon`$ is $`10^{-3}`$ of the range or finer (computed from the formulas of
section 4.1 for a field of magnitude near its range; the float slack of a large level adds to it).

### 3.4 What the theorem says and what it does not

It states that, for a finite field, positive weights, a uniform quantizer of a residual whose prediction does not depend
on the offset, **one** functional per region and $`K \ge sW/(2T)`$, a conserving offset exists, that the pointwise error
stays at most $`s/2 = \varepsilon_q`$ whatever the offset, and that the integral of the region is within $`T`$. It does not say that
the offsets are free (they cost up to $`\log_2 K`$ bits a region, and they change the codes), that the method applies to a
compressor used as a black box (there is no grid to shift), or to several functionals per region (the step argument needs a
single number per region). We did not find the existence statement in what we searched (section 9), which is not a claim
that nobody has stated it; the averaging step is elementary.

### 3.5 What the choice among conserving offsets cannot cost

Which conserving offset a region takes is the encoder's choice (section 4.2), and the choice is bounded from two sides for
any base with a residual grid, whichever way it codes its residual:

* where the zero offset conserves every region (and always without a tolerance, `offset-grid`), the payload is at most that
  of the base at the same bound plus a constant offsets stream;
* with a tolerance, `offset_choice="rate"` never writes more payload than `"smallest-error"`.

Both follow from how the choice ends: the assignment on the candidate closest to zero, the assignment on the smallest
errors and the best one found by the search are each measured with the coder of the base, offsets stream included, and the
smallest is kept (`tests/certify/test_rate_choice.py`).

## 4. The offset mechanism

### 4.1 Budgets

There is no box. With $`\sigma`$ the float slack of the values (the rounding of the cast to float32 and float64 guards) the base
runs at

```math
\varepsilon_q = \varepsilon - \delta - \sigma, \tag{2}
```

and the integral tolerance used inside is $`\tau' = \tau - (\delta + \sigma_{\rm int}) W_{\max}`$, with $`\sigma_{\rm int}`$ the slack of the sums and
$`W_{\max} = \max_k W_k`$ (`_Plan`). The encoder raises `ValueError` when $`\varepsilon_q \le 0`$ or $`\tau' \le 0`$: $`\tau`$ must exceed the decoder
tolerance times the largest region weight.

### 4.2 The choice

The base codec encodes the field once at $`\varepsilon_q`$ and splits its description into the prediction $`p`$ and the codes of its
residual (`Codec.residual_parts`). The base's side choices (trees, patch symbols) are made without the offsets. For every
region the candidates are the offsets with $`|E_k(j)| \le \tau'`$ computed on $`r = u - p`$ (`region_errors`); by the theorem there
is at least one (an offset left out only by the rounding of the errors is taken as the closest one, and the final check
judges it). Among the candidates `offset_choice="rate"` (the default) takes the one that codes cheapest: the bits of the
symbols that change with the region's codes (its own and, when the base codes differences, those of its successors) under
the static histogram of the field's current symbols, plus the bits of the index under the running counts of the indices
of the other regions. Regions are visited in order; the histogram is rebuilt after each pass; at most four passes
run, ending early when nothing changes or the payload gains less than 5e-4 of itself; they are compared under one static
table. Three assignments are then measured with the coder the base writes its residual with (one static table for a plain
base, the adaptive coder otherwise) plus the offsets stream, and the smallest is kept, a tie keeping the earlier: every
region on its candidate closest to zero offset, every region on its smallest $`|E_k|`$, and the best pass (section 3.5).
`offset_choice="smallest-error"` takes the candidate with the smallest $`|E_k|`$ instead. Both are encoder decisions.

The codes are $`q_i = \operatorname{rint}((r_i - o_{j_k})/s)`$ with $`k`$ the region of $`i`$, re-coded in the base's residual stream; the
base's escapes are empty. The indices $`j_k`$ travel in the stream `offsets`, the last one, as the smaller of `ans-static` and
`raw` at $`\lceil \log_2 K \rceil`$ bits each (the static one on a tie); it is absent when $`K = 1`$. The other streams of the base are
those it wrote at $`\varepsilon_q`$, and its progressive prefixes are unchanged.

### 4.3 The decoder, and the guarantee across platforms

The decoder computes the base prediction $`p`$ and, in float64,

```math
v_i = p_i + \big(s\,q_i + o_{j_k}\big), \tag{3}
```

then casts to the source dtype. Before returning a description, the encoder decodes it in the same process and checks the
bound at every value and the tolerance on every region; a violation raises `RuntimeError`.

**Theorem.** Let a decoder platform compute a prediction $`\tilde p`$ with $`|\tilde p_i - p_i| \le \delta`$, and evaluate (3) with the stored
codes and offsets. Then $`|\tilde v_i - u_i| \le \varepsilon`$ for every $`i`$ and $`\left|\sum_{i\in P_k} w_i(\tilde v_i - u_i)\right| \le \tau`$ for every region.

*Proof.* The codes and offsets are integers and indices read from the streams, so every platform uses the same $`q`$ and
$`j_k`$. On the encoder $`v_i - u_i = s\,q_i + o_{j_k} - r_i`$, the rounding error of $`r_i - o_{j_k}`$, at most $`s/2 = \varepsilon_q`$ in magnitude. Then
$`|\tilde v_i - u_i| \le |\tilde p_i - p_i| + |v_i - u_i| \le \delta + \varepsilon_q = \varepsilon - \sigma \le \varepsilon`$ (the float cast is inside $`\sigma`$). For the integral,
$`\left|\sum w_i(\tilde v_i - u_i)\right| \le \left|\sum w_i (v_i - u_i)\right| + \sum w_i |\tilde p_i - p_i| \le \tau' + \delta W_k \le \tau' + \delta W_{\max} = \tau - \sigma_{\rm int} W_{\max} \le \tau`$,
with the float arithmetic of the sums inside $`\sigma_{\rm int}`$. $`\qquad\square`$

For the Lorenzo codec $`p`$ is zero and the codes are integers, so $`\tilde p = p`$ exactly on every platform. For a learned base
$`p`$ is a network output: the statement holds where the platform's $`p`$ is within $`\delta`$ of the encoder's. A description in
double precision (the default) meets that on another processor or a graphics card; one in single precision is only known to
on the machine that wrote it ([architecture.md](architecture.md), decoder platforms). There is no
iterate or multiplier to agree on. `decode(..., backend="torch")` evaluates (3) with torch and gives the same values.

## 5. Which bases have a residual grid

A codec exposes its grid with `Codec.residual_grid`: `lorenzo`, `legendre`, `patch-pca`, `shape-gain-vq`, `vqvae`, `fsq`,
`rfsq`, `set-field` and `tessellation` (hence `tesela`). The black boxes (`zstd`, `sz3`, `zfp`, `sperr`) and
`ae-predictor` do not, and no offset can be chosen for them. `mechanism="auto"` takes the projection for those, for three
functionals per region, when the count $`K`$ exceeds 4096 and when any of `beta`, `anchor`, `offsets` or
`target_prediction` of the projection is given; the offsets otherwise, and always when `offset_count` or `offset_choice`
is given (which is refused where the offsets cannot run). The header records the mechanism taken, and a header without it is a projection, so
descriptions of earlier releases decode unchanged.

The codec `offset-grid` is the same base with offsets chosen for rate alone and no tolerance. It isolates the price of
conservation: offsets also help the base itself (the grid they pick can code cheaper than the grid at zero), so a ratio
below 1 against the plain base is not conservation at negative cost. The price is `certified` against `offset-grid`.

## 6. The projection

The mechanism of releases up to 0.01.003, and of the bases without a residual grid since. The diagram of the box and the
projection is [certified_projection.svg](svg/certified_projection.svg).

![A region, its boxes and the projection](svg/certified_projection.svg)

### 6.1 The construction

Notation: $`\beta \in (0,1)`$ the share of $`\varepsilon`$ given to the projection; $`b = \beta\varepsilon`$ the box half-width; $`\delta`$ the decoder
tolerance (how far another platform's base reconstruction $`v^0`$ or arithmetic may differ); $`\sigma`$ and $`\sigma_{\rm int}`$ the float
slacks (`_slacks`).

**Budget.** The base codec runs at
```math
\varepsilon_q = \varepsilon - b - \delta - \sigma \tag{4}
```
so that $`|v^0_i - u_i| \le \varepsilon_q`$. If $`\varepsilon_q \le 0`$ the encoder raises `ValueError` naming the box and the tolerance.

**Targets.** The encoder quantizes the region integrals $`I_k = \sum_{i \in P_k} w_i u_i`$ with step $`2\tau'`$:
```math
n_k = \operatorname{rint}\!\left(\frac{I_k}{2\tau'}\right), \qquad \hat I_k = 2\tau' n_k, \qquad |\hat I_k - I_k| \le \tau' \tag{5}
```
with $`\tau'`$ and $`W_{\max}`$ as in section 4.1. The integer codes $`n_k`$ go to the `targets` stream, predicted from the base
reconstruction when the base codec is bit exact and from neighbouring regions otherwise (`target_prediction`).

**Projection.** The decoder computes $`d_k = \hat I_k - \sum_{i\in P_k} w_i v^0_i`$ and the field
```math
v_i = v^0_i + \operatorname{clip}(\lambda_k,\,-b_i,\,b_i),\qquad \sum_{i \in P_k} w_i \operatorname{clip}(\lambda_k,-b_i,b_i) = d_k \tag{6}
```
with $`b_i = b`$ except $`b_i = 0`$ for escaped values and for values of a region stored exactly. This is the minimizer of
$`\tfrac12\sum_i w_i(v_i - v^0_i)^2`$ subject to $`\sum_{i\in P_k} w_i v_i = \hat I_k`$ and $`|v_i - v^0_i| \le b_i`$: the Lagrangian of region $`k`$ is
minimized value by value by $`v_i - v^0_i = \operatorname{clip}(\lambda_k, -b_i, b_i)`$, and $`\lambda_k`$ is the multiplier of the integral
constraint (the module docstring calls the pair the KKT point).

Writing $`g_k(\lambda) = \sum_{i \in P_k} w_i \operatorname{clip}(\lambda, -b_i, b_i)`$, the function $`g_k`$ is nondecreasing, piecewise linear, equals
0 at 0 and saturates at $`\pm B_k`$ with $`B_k = \sum_{i\in P_k} w_i b_i`$. Equation (6) has a root if and only if $`|d_k| \le B_k`$, the region is
then *feasible*. When $`|d_k| \gt B_k`$ the multiplier saturates at the edge of the box and the integral is not reached; the
encoder never sends such a region unrefined (section 6.3).

### 6.2 Solvers

**One functional per region: an exact vectorised solve.** Take $`d \ge 0`$ (the sign is restored at the end). The root $`\mu`$ of
$`\sum_i w_i \min(\mu, b_i) = d`$ is found without iteration. Sort the values of the region by $`b_i`$ ascending, and let
$`f(\mu) = \sum_i w_i \min(\mu, b_i)`$. At the breakpoint $`b_{(j)}`$,
```math
f(b_{(j)}) = \sum_{l \le j} w_{(l)} b_{(l)} + b_{(j)} \sum_{l \gt j} w_{(l)} \tag{7}
```
and $`f`$ is linear between consecutive breakpoints with slope $`\sum_{l \gt j} w_{(l)}`$. The first $`j`$ with $`f(b_{(j)}) \ge d`$ holds the
root, $`\mu = b_{(j-1)} + (d - f(b_{(j-1)})) / \sum_{l \ge j} w_{(l)}`$. One `lexsort` by (region, box), one cumulative sum and one
segment search do this for all regions at once (`_solve_k1`); there is no loop over regions or values. A region whose
target is out of reach gets the largest box of the region (saturation).

**Three functionals per region: semismooth Newton.** With `functionals=3` the constraints are the integral and the two
first moments about the weighted centroid. For the first two coordinates $`(x, y)`$ of the points and the weighted centroid
$`(\bar x_k, \bar y_k)`$,
```math
\phi_i = (1,\; x_i - \bar x_k,\; y_i - \bar y_k)^T, \qquad \sum_{i\in P_k} w_i\,\phi_i\,v_i = \hat I_k \in \mathbb{R}^3 .
```
The decoded field is $`v_i = v^0_i + \operatorname{clip}(\phi_i^T\lambda_k, -b_i, b_i)`$ with $`\lambda_k \in \mathbb{R}^3`$ the root of
```math
F(\lambda) = \sum_{i \in P_k} w_i\,\phi_i \operatorname{clip}(\phi_i^T\lambda,-b_i,b_i) - d_k = 0 .
```
$`F`$ is the gradient of the convex function $`\Psi(\lambda) = \sum_i w_i\,\psi_{b_i}(\phi_i^T\lambda) - d_k^T\lambda`$, with $`\psi_b(t) = t^2/2`$ for
$`|t| \le b`$ and $`b|t| - b^2/2`$ otherwise (a Huber function), which follows from minimizing the Lagrangian over each $`v_i`$
(derivation from the KKT conditions above); so the root is the minimizer of a convex function. `_newton_region` iterates
```math
\lambda \leftarrow \lambda - \alpha\,J^{-1}F(\lambda), \qquad J = \sum_{i:\,|\phi_i^T\lambda| \lt b_i} w_i\,\phi_i\phi_i^T + 10^{-12} W_k \mathrm{Id},
```
with $`\alpha`$ found by Armijo backtracking (factor 1/2, floor $`10^{-10}`$, constant $`10^{-4}`$) on the scaled residual
$`\max_j |F_j| / \sum_i w_i b_i |\phi_{ij}|`$, at most 50 iterations and a scaled tolerance of $`10^{-12}`$. The moment tolerances are
$`\tau' L_k`$ with
```math
L_k = \sqrt{\frac{\sum_{i \in P_k} w_i\left((x_i-\bar x_k)^2 + (y_i - \bar y_k)^2\right)}{W_k}}
```
the weighted radius of the region (1 when the region is a single point), and the three functionals are quantized with
steps $`2\tau'`$, $`2\tau' L_k`$, $`2\tau' L_k`$.

The torch decoder platform (`teselado.learned.project.project_torch`) implements both solves in float64 with the same
constants; the one-functional solve uses two stable sorts and `torch.segment_reduce` over a stable label order, so it is
deterministic on CUDA (no atomics).

### 6.3 Feasibility and refinement

A region is accepted when it is feasible with a margin of $`\delta`$ on every box:
```math
|d_k| \le \sum_{i \in P_k} w_i \max(b_i - \delta, 0) \tag{8}
```
(`feasible`; for three functionals the semismooth solve with the reduced boxes must reach a scaled residual of $`10^{-9}`$). The
encoder also accepts a one-functional region whose integral $`\sum w_i v^0_i`$ is already within $`\tau'`$ of the true one, since the
projection moves the integral from $`\sum w_i v^0_i`$ towards $`\hat I_k`$ and never past it; this only avoids needless refinement,
the final verification decides.

An infeasible region is refined:

* **One functional, value-level marked refinement** (`_mark_region`). Let $`a_i = u_i - v^0_i`$. Among the values with
  $`\operatorname{sign}(a_i) = \operatorname{sign}(d_k)`$ and $`b_i \gt 0`$, in decreasing order of $`w_i|a_i|`$, the encoder re-codes the fewest that
  make the region feasible (or bring its integral within $`\tau'`$): each at level $`\ell`$ means the residual $`a_i`$ quantized with
  step $`2\varepsilon_q / 4^{\ell}`$, so its error is at most $`\varepsilon_q / 4^{\ell}`$ and it keeps its box. Level 1 is tried first, then
  levels 2 and 3 on the same candidates.
* **Exact storage, level 4.** A region that no level makes feasible stores its values exactly (box 0, raw values after the
  escape coder's layout).
* **Three functionals, region-level.** No sign rule exists for three functionals, so whole regions are refined at rising
  levels (each pass raises the level of some infeasible region; at most four passes).

The refined values cost positions (gaps between refined values of a region, `refine.positions`) and codes
(`refine.residual`). Before returning, the encoder decodes in the same process and checks the bound at every value and the
tolerance of every functional of every region (`_verify`); a violation raises `RuntimeError` naming it.

### 6.4 The mean anchor

On a field with a near-constant background, the base codec's errors are frozen at a bias (Lorenzo predicts the first value
as 0, so a constant background decodes with an error near the bound on all its values), and every region integral is then
off by a multiple of the tolerance (measured in [pull request 6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6):
about 49 tolerances per 16 x 16 block on a turbulent radiative layer field). The `anchor` parameter fixes this:

```math
m_k = \operatorname{rint}\!\left(\frac{\bar u_k}{2b}\right), \qquad A_i = 2b\,m_k \ (i \in P_k), \qquad \bar u_k = \frac{1}{W_k}\sum_{i\in P_k} w_i u_i \tag{9}
```

The description first carries $`m_k`$ (stream `anchor`, predicted by the Lorenzo difference over the block grid when the
regions are grid blocks, by the previous region otherwise). The base codec then codes $`u - A`$ in float64 at $`\varepsilon_q`$, and
the decoder rebuilds $`v^0 = A + \text{decode}(\text{base})`$. The anchor adds back exactly what the base was given to subtract,
so the base's bound is the bound of $`v^0`$. `anchor="auto"` (default) encodes with and without the anchor for every box share
and keeps the smaller description, a tie keeping `none`. The decoder reads a description without `anchor` as `none` and
refuses a header that says `auto`.

Measured effect with release 0.01.000, before region grid offsets
([pull request 6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6); six held-out fields of the turbulent radiative
layer case, median rate as a multiple of plain Lorenzo's rate at eps = 1e-2, 1e-3, 1e-4 of the range): 2.438, 1.477 and
1.338 without the anchor, 1.419, 1.189 and 1.080 with it; largest error 0.9997 eps, largest integral error 0.9884 tau. There
is an information floor at the loosest bound: the integrals at tau = 0.01 eps W cost about 11 bits per region when coded in
full, 8.7 percent of Lorenzo's rate at eps = 1e-2 on those fields (measured by the authors with release 0.01.000).

### 6.5 Region grid offsets of the projection

The `offsets` parameter is older than the offset mechanism and serves the projection: it shifts the grid of a base that
quantizes values on a uniform grid (`Codec.value_grid`; `lorenzo` does) so that regions need less refinement. It does not
by itself hold any integral. The base reconstructs $`v^0_i = s\,\operatorname{rint}(u_i/s)`$ with $`s = 2\varepsilon_q`$. Its error lies in
$`[-s/2, s/2]`$ at every value, but on a smooth field the errors of neighbouring values are not independent: the field moves by
less than one grid step across a region, so most of the region's values round the same way and the weighted region mean of
the error is far from zero. The region is feasible only when $`|d_k| \le \sum_{i\in P_k} w_i b`$, that is when the mean error is
inside the box $`b = \beta\varepsilon`$ (section 6.3); with independent errors a region would fail that test about 2 percent of the time
at $`\beta = 0.08`$, with correlated rounding most regions fail and are refined, and the refinement streams are most of the
overhead of the recovery.

For $`K`$ offsets of this parameter and the field after the anchor $`u^1 = u - A`$ (or $`u`$),

```math
o_j = \frac{j\,s}{K}, \qquad e^{(j)}_i = s\,\operatorname{rint}\!\left(\frac{u^1_i - o_j}{s}\right) + o_j - u^1_i, \qquad E_{kj} = \sum_{i\in P_k} w_i\,e^{(j)}_i, \qquad j_k = \arg\min_j |E_{kj}| \tag{10}
```

(the smallest $`j`$ on a tie), $`O_i = o_{j_k}`$ for $`i \in P_k`$. The base codes $`u^1 - O`$ at $`\varepsilon_q`$, the decoder rebuilds
$`v^0 = A + O + \text{decode}(\text{base})`$, and the indices $`j_k`$ travel in the `offsets` stream (static ANS over the $`R`$ symbols, at
most $`\log_2 K`$ bits a region before entropy coding; absent when $`K = 1`$). Shifting the grid changes which of the $`K`$
translates of the rounding the region sees, so the region mean error is at most about $`s/(2K)`$ in the best case instead of
an arbitrary value in $`[-s/2, s/2]`$.

Why the pointwise bound still holds. The base is a $`\varepsilon_q`$-bounded codec of the field it is given, $`u^1 - O`$, so
$`|\text{decode}_i - (u^1_i - O_i)| \le \varepsilon_q`$; adding $`O_i`$ back gives $`|v^0_i - u_i| \le \varepsilon_q`$ with no change of the argument of
section 6.6 (the box, the clip and $`\delta`$ are untouched). The only new term is the float64 addition of $`O`$, one more rounding
of the size of the arithmetic guard that `_slacks` already reserves (eight times $`2^{-52}`$ times the magnitude); a test with
values just below $`2^{10}`$, $`2^{20}`$ and $`2^{30}`$ and $`\varepsilon`$ of 300 to 3000 float spacings checks that the verified bound holds, so the
guard is unchanged. The encoder verifies the bound and every integral in process as before. Only the zeroth moment (the
weighted sum) is minimized when `functionals=3`; the first moments are left to the box and the refinement.

Choice of $`K`$. `offsets="auto"` tries $`K = 1`$ and $`K = 16`$ inside every box share and anchor trial, $`K = 1`$ first, and keeps the
fewest payload bits, a tie keeping the description of the release before offsets existed. The box shares of
`beta="auto"` are 0.02, 0.035, 0.05, 0.08, 0.12 and 0.16: without offsets the choice sat at the top of the old grid (0.08) on
35, 33 and 26 of 36 held-out turbulent radiative layer fields at eps = 1e-2, 1e-3 and 1e-4 of the range (measured by the
authors with release 0.01.001), so the grid was widened. A base without a value grid (`tessellation`, `sz3`) has no uniform
grid to shift: `"auto"` means $`K = 1`$ there and an explicit $`K \gt 1`$ raises `ValueError`.

Measured effect, turbulent radiative layer case (held-out fields of 128 x 384, regions of 16 x 16, $`\tau = 0.01\,\varepsilon`$ per unit
weight, Lorenzo base).

* The cause, at $`\beta = 0.08`$: 90, 71 and 59 percent of the regions had a base mean error above the box at eps = 1e-2, 1e-3 and
  1e-4 of the range, where independent rounding errors would give 2 percent
  ([issue 22](https://github.com/fsantibanezleal/CAOS_Teselado/issues/22), 12 held-out fields, release 0.01.001). With 16
  offsets the share was 0 percent (measured by the authors with release 0.01.001 on the same fields).
* Before offsets (release 0.01.001, anchor and beta `auto`), the rate as a multiple of plain Lorenzo's was 1.480, 1.184 and
  1.094 on 12 held-out fields ([pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23)). A first run with
  the offsets chosen outside the codec, at $`\beta = 0.08`$, gave 1.103, 1.045 and 1.033 (measured by the authors with release
  0.01.001, 12 held-out fields).
* With offsets (release 0.01.002, all parameters `"auto"`, 12 held-out fields,
  [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23)): 1.073, 1.044 and 1.027, against 1.361, 1.109
  and 1.085 with `offsets=1` and the wider beta grid; largest error 0.9984 eps and largest integral error 0.9889 tau; median
  encode 0.66 s a field (0.36 s without offsets).

### 6.6 The guarantee of the projection and its proof

**Theorem.** Let the base codec satisfy $`|v^0_i - u_i| \le \varepsilon_q`$ on the encoder, with escaped and exact values reproduced exactly
($`b_i = 0`$ there). Let a decoder platform compute a base reconstruction $`\tilde v^0`$ with $`|\tilde v^0_i - v^0_i| \le \delta`$ and any multiplier
$`\tilde\lambda_k`$ (a real number, however obtained), and output $`\tilde v_i = \tilde v^0_i + \operatorname{clip}(\tilde\lambda_k, -b_i, b_i)`$. Then:

(a) $`|\tilde v_i - u_i| \le \varepsilon`$ for every $`i`$ (the cast to the source dtype is covered by the slack $`\sigma`$);

(b) if every region is feasible with margin $`\delta`$ in the sense of (8), and the platform's multiplier solves the region's
equation to the solver tolerance, then $`\left|\sum_{i\in P_k} w_i(\tilde v_i - u_i)\right| \le \tau`$.

*Proof of (a).* By the triangle inequality,
```math
|\tilde v_i - u_i| \le |\tilde v_i - \tilde v^0_i| + |\tilde v^0_i - v^0_i| + |v^0_i - u_i| \le b_i + \delta + \varepsilon_q \le b + \delta + \varepsilon_q = \varepsilon - \sigma \le \varepsilon,
```
where the first term is at most $`b_i`$ because the output of $`\operatorname{clip}(\cdot, -b_i, b_i)`$ lies in $`[-b_i, b_i]`$ whatever its argument, and
the last equality is (4). The step holds for every $`\tilde\lambda_k`$, which is why the pointwise bound does not depend on how a
platform computes the multiplier. $`\square`$

*Proof of (b).* The platform's right-hand side is $`\tilde d_k = \hat I_k - \sum w_i\tilde v^0_i`$ and $`|\tilde d_k - d_k| \le \delta W_k`$, so (8) gives
$`|\tilde d_k| \le \sum_i w_i b_i`$ (the margin $`\delta`$ on every box absorbs the shift of the right-hand side): the equation (6) of the
platform has a root. A multiplier solving it to the solver tolerance gives $`\sum_{i\in P_k} w_i \tilde v_i = \hat I_k`$ up to that tolerance,
hence $`\left|\sum w_i(\tilde v_i - u_i)\right| \le |\hat I_k - I_k| + \text{tolerance} \le \tau' + (\delta + \sigma_{\rm int}) W_{\max} = \tau`$ by (5). The guards $`\sigma_{\rm int}`$ are
in the definition of $`\tau'`$ to absorb the float arithmetic of the sums. $`\square`$

Where a decoder differs from the encoder by more than $`\delta`$ in $`v^0`$ (a learned base in single precision on another
machine), statement (a) needs $`\delta`$ replaced by the measured difference, and the guarantee across platforms is the
guarantee of the projection given $`v^0`$ (see [architecture.md](architecture.md), decoder platforms).

**Tolerance for the moments** (three functionals): statement (b) holds per functional with $`\tau' L_k`$ in place of $`\tau'`$ for the two
moments.

## 7. Parameters

| Parameter | Default | Acts on | Meaning |
|---|---|---|---|
| `base`, `base_params` | `lorenzo`, `{"order": 1}` | both | Any registered error-bounded codec |
| `mechanism` | `"auto"` | selects | `auto`, `offset` or `projection` (section 5). `offset` asked where it cannot run raises `ValueError` naming why |
| `offset_count` | none: $`\lfloor \varepsilon_q W_{\max}/\tau' \rfloor + 1`$ | offsets | The number of offsets $`K`$, at most 65536; a smaller one that leaves a region without a conserving offset raises `ValueError`. Refused where the offsets cannot run |
| `offset_choice` | `"rate"` | offsets | `rate` or `smallest-error` (section 4.2). Refused where the offsets cannot run |
| `beta` | `"auto"` | projection | Share of eps given to the box. A number fixes it and, under `auto`, selects the projection. `"auto"` encodes at 0.02, 0.035, 0.05, 0.08, 0.12 and 0.16 and keeps the fewest payload bits |
| `anchor` | `"auto"` | projection | `none`, `means` or `auto` (section 6.4); a value other than `auto` selects the projection |
| `offsets` | `"auto"` | projection | 1, 2, 4, 8, 16, 32 or `auto` (section 6.5): grid offsets a region chooses among on a value-grid base; `auto` tries 1 and 16 there, 1 elsewhere; a value other than `auto` selects the projection |
| `target_prediction` | `base` if the base class is `bit_exact_decode`, else `neighbors` | projection | How the target codes are predicted; under `auto` giving it selects the projection |
| `regions` | `blocks` | both | `blocks`, `leaves` (the same request) or `given` (caller labels, stored as `labels_sha256`) |
| `block` | 16 | both | Cells per axis of a region block, or `block * block` points per k-d leaf |
| `functionals` | 1 | both | 1 (the integral) or 3 (the integral and two moments); 3 selects the projection |
| `delta` | `min(1e-6 * range, 1e-3 * eps)` | both | The decoder tolerance. The default was `min(1e-6 range, 0.01 eps)` in the first design; at eps = 1e-4 of the range and tau = 0.01 eps W it left no integral tolerance ($`\tau' = \tau - \delta W = 0`$) |

`encode(values, domain, eps, *, tau, delta=None, eps_rel=None, value_range=None, labels=None)` needs `tau`; `decode` needs
`labels` for `given` regions.

## 8. Measured cost

### 8.1 Payload over plain Lorenzo, release 0.01.004

Measured by the authors with release 0.01.004 on validation fields: the median over the fields of the payload bits divided by
those of plain `lorenzo` at the same bound. Bounds are fractions of the value range of the case's training fields, and
$`\tau = 0.01\,\varepsilon W`$ with $`W`$ the weight of a full region. Every payload is that of a description decoded from its own
bytes, with every value checked within $`\varepsilon`$ and, for the methods that hold them, every region integral within $`\tau`$; the worst
error of `certified` was 0.9999 of $`\varepsilon`$ and its worst integral error 0.9894 of $`\tau`$. The fields, their $`\varepsilon`$ and $`\tau`$ and the
payload bits of every method are in [data/payload_0_01_004.csv](data/payload_0_01_004.csv). The datasets: Darcy flow, shallow
water and diffusion-reaction (PDEBench), the lid-driven cavity (CFDBench), ERA5 2 m temperature on a 64 x 32 grid
(WeatherBench 2), the turbulent radiative layer (The Well), AirfRANS pressure on meshes, Nyx baryon density and Hurricane
Isabel pressure (SDRBench), the last two as one 3-D block each.

The recovery, its other rule, the same offsets with no integral asked, and both bases with the residual coded by classes
(`residual_coding="adaptive"`):

| Case | eps | fields | `certified` | `certified`, `smallest-error` | `offset-grid` | `lorenzo`, adaptive | `certified` over `lorenzo`, adaptive |
|---|---|---|---|---|---|---|---|
| Darcy flow | 1e-2 | 12 | 0.960 | 1.147 | 0.923 | 0.976 | 0.919 |
| Darcy flow | 1e-3 | 12 | 0.958 | 1.020 | 0.943 | 0.966 | 0.932 |
| Darcy flow | 1e-4 | 12 | 0.978 | 1.017 | 0.967 | 0.878 | 0.847 |
| radiative layer | 1e-2 | 12 | 0.967 | 1.048 | 0.899 | 0.675 | 0.642 |
| radiative layer | 1e-3 | 12 | 0.984 | 1.027 | 0.958 | 0.732 | 0.729 |
| radiative layer | 1e-4 | 12 | 0.986 | 1.012 | 0.975 | 0.753 | 0.748 |
| cavity | 1e-2 | 12 | 0.954 | 1.125 | 0.879 | 1.000 | 0.949 |
| cavity | 1e-3 | 12 | 0.990 | 1.037 | 0.968 | 0.948 | 0.944 |
| cavity | 1e-4 | 12 | 0.995 | 1.008 | 0.990 | 0.927 | 0.921 |
| ERA5 2 m temperature | 1e-2 | 12 | 0.976 | 1.014 | 0.966 | 1.000 | 0.976 |
| ERA5 2 m temperature | 1e-3 | 12 | 1.003 | 1.006 | 1.001 | 1.000 | 1.003 |
| ERA5 2 m temperature | 1e-4 | 12 | 0.997 | 1.006 | 0.997 | 1.000 | 0.997 |
| shallow water | 1e-2 | 12 | 1.004 | 1.052 | 0.954 | 0.725 | 0.743 |
| shallow water | 1e-3 | 12 | 0.992 | 1.028 | 0.982 | 0.717 | 0.719 |
| shallow water | 1e-4 | 12 | 1.001 | 1.007 | 0.998 | 0.756 | 0.759 |
| diffusion-reaction | 1e-2 | 12 | 0.843 | 1.189 | 0.685 | 0.960 | 0.828 |
| diffusion-reaction | 1e-3 | 12 | 0.949 | 1.026 | 0.924 | 1.000 | 0.947 |
| diffusion-reaction | 1e-4 | 12 | 1.005 | 1.010 | 1.001 | 0.826 | 0.821 |
| AirfRANS | 1e-2 | 3 | 0.842 | 3.193 | 0.822 | 1.000 | 0.842 |
| AirfRANS | 1e-3 | 3 | 0.850 | 1.474 | 0.834 | 0.846 | 0.755 |
| AirfRANS | 1e-4 | 3 | 0.943 | 1.072 | 0.941 | 0.816 | 0.768 |
| Nyx | 1e-2 | 1 | 1.089 | 1.089 | 1.089 | 0.489 | 0.578 |
| Nyx | 1e-3 | 1 | 1.163 | 1.163 | 0.936 | 0.472 | 0.636 |
| Nyx | 1e-4 | 1 | 0.814 | 1.139 | 0.374 | 0.357 | 0.308 |
| Isabel | 1e-2 | 1 | 0.701 | 1.041 | 0.631 | 0.801 | 0.537 |
| Isabel | 1e-3 | 1 | 0.943 | 1.022 | 0.933 | 0.890 | 0.828 |
| Isabel | 1e-4 | 1 | 0.971 | 1.001 | 0.969 | 0.943 | 0.914 |

A ratio below 1 is not conservation at negative cost: compare with `offset-grid`, which has the same offsets and no
constraint. The difference between these two columns is what the integrals cost, and the difference between `certified` and
`smallest-error` is what the `rate` choice saves. Over an adaptive base the offsets are priced on the differences; the last two
columns are also ratios over plain `lorenzo`, so their quotient is the cost over the adaptive base.

On Nyx, plain Lorenzo writes 45 bytes at eps 1e-2, so a few bytes of offsets move the ratio: `certified` and `offset-grid`
write 49 (45 of residual and 4 of offsets). At 1e-3 `certified` writes 399 bytes against 343 of Lorenzo and at 1e-4 5222
against 6417.

The methods that keep both properties, each run over `lorenzo` by its codec ([codecs.md](codecs.md)) on the same fields, at the
same $`\tau`$ (`running-budget` with the paper's rule, its default, and with `early_share` 2.0):

| Case | eps | `certified` | `restore` | `running-budget`, `early_share` 2.0 | `running-budget` | `tightened-bound` |
|---|---|---|---|---|---|---|
| Darcy flow | 1e-2 | 0.960 | 2.705 | 3.410 | 4.434 | 4.012 |
| Darcy flow | 1e-3 | 0.958 | 1.375 | 2.956 | 3.696 | 3.546 |
| Darcy flow | 1e-4 | 0.978 | 1.517 | 3.823 | 4.493 | 4.393 |
| radiative layer | 1e-2 | 0.967 | 3.391 | 4.701 | 5.328 | 4.987 |
| radiative layer | 1e-3 | 0.984 | 2.936 | 3.504 | 3.853 | 3.732 |
| radiative layer | 1e-4 | 0.986 | 2.499 | 2.725 | 3.016 | 2.964 |
| cavity | 1e-2 | 0.954 | 2.938 | 6.296 | 7.897 | 7.284 |
| cavity | 1e-3 | 0.990 | 1.761 | 4.274 | 5.117 | 4.938 |
| cavity | 1e-4 | 0.995 | 1.423 | 3.147 | 3.595 | 3.542 |
| ERA5 2 m temperature | 1e-2 | 0.976 | 1.447 | 4.435 | 5.194 | 5.108 |
| ERA5 2 m temperature | 1e-3 | 1.003 | 1.167 | 3.250 | 3.645 | 3.795 |
| ERA5 2 m temperature | 1e-4 | 0.997 | 1.081 | 2.342 | 2.436 | 2.391 |
| shallow water | 1e-2 | 1.004 | 3.769 | 3.774 | 4.475 | 4.220 |
| shallow water | 1e-3 | 0.992 | 2.752 | 3.056 | 3.056 | 2.978 |
| shallow water | 1e-4 | 1.001 | 1.832 | 2.085 | 2.107 | 2.104 |
| diffusion-reaction | 1e-2 | 0.843 | 3.035 | 5.108 | 7.002 | 6.307 |
| diffusion-reaction | 1e-3 | 0.949 | 1.604 | 4.110 | 4.934 | 4.759 |
| diffusion-reaction | 1e-4 | 1.005 | 1.330 | 3.275 | 3.786 | 3.677 |
| AirfRANS | 1e-2 | 0.842 | 3.893 | 10.2 | 12.1 | 37.7 |
| AirfRANS | 1e-3 | 0.850 | 3.530 | 3.544 | 4.100 | 14.4 |
| AirfRANS | 1e-4 | 0.943 | 1.134 | 1.632 | 1.782 | 5.487 |
| Nyx | 1e-2 | 1.089 | 1.000 | 71.8 | 199 | 142 |
| Nyx | 1e-3 | 1.163 | 140 | 321 | 321 | 288 |
| Nyx | 1e-4 | 0.814 | 38.9 | 44.1 | 51.9 | 48.9 |
| Isabel | 1e-2 | 0.701 | 3.264 | 6.500 | 7.194 | 6.956 |
| Isabel | 1e-3 | 0.943 | 1.401 | 2.349 | 2.769 | 2.673 |
| Isabel | 1e-4 | 0.971 | 1.098 | 2.504 | 2.994 | 2.954 |

In 224 of the 231 pairs of field and bound `certified` wrote the fewest bits of these five columns. In the other seven `restore`
did, by 4 to 42 bytes. One is Nyx at 1e-2, where plain Lorenzo already holds every integral and the offsets still write their 4 bytes. The
other six are the first snapshot of one radiative layer and of one shallow water simulation at the three bounds, almost
constant fields that plain Lorenzo writes in 27 to 69 bytes: there a finer bound costs a few bytes, and `restore` takes one
($`g`$ from 6 to 7.5).

The two published methods search their global bound $`\varepsilon'/2^g`$ on the whole field. For `running-budget` with `early_share` 2.0 the
search ended at $`g = 6`$ in 178 of the 231 pairs, and without it ($`g = 0`$) the same descriptions would be 1.22 times as large in
the median. `early_share` 2.0 wrote fewer bits than the paper's rule in 205 pairs and the same in 26. The size of `restore`
is a jagged function of its bound, and its search ended anywhere from $`g = 0`$ (70 pairs) to $`g = 7.5`$.

The largest ratios are those of Nyx, which is mostly far below $`\varepsilon`$: plain Lorenzo writes 0.000172, 0.001308 and 0.024479 bits
per value there at the three bounds. A method that holds an integral by bounding values more tightly has to resolve the
values of the whole region, while an offset moves the region at once and leaves its codes as they are.

Over the trained tessellation, against the same tessellation at the same bound with no integral asked, its residual coded
`plain` and `adaptive`:

| Case | eps | fields | `tesela`, plain residual | `tesela`, adaptive residual |
|---|---|---|---|---|
| shallow water | 1e-2 | 4 | 1.034 | 1.014 |
| shallow water | 1e-3 | 4 | 1.023 | 1.011 |

On these fields the adaptive residual makes the tessellation 0.37 and 0.35 times as large as the plain one in the median, and `tesela` over
it writes 0.77 and 0.75 times the bits of plain Lorenzo at the two bounds (0.72 to 0.79 on three fields; 1.39 and 1.41 on the first
snapshot of a simulation, which is almost constant and takes 66 and 69 bytes with Lorenzo). The payloads are in
[data/payload_tessellation_0_01_004.csv](data/payload_tessellation_0_01_004.csv).

The projection was not run on all these cases. Measured by the authors, the payload over Lorenzo was 1.187, 1.021 and 1.035
on the Darcy validation fields (12 fields, release 0.01.003) and 1.073, 1.044 and 1.027 on 12 held-out radiative layer fields
(release 0.01.002, [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23)). On Isabel the projection
wrote 53999 bytes against 53349 of Lorenzo at 1e-2 and 221605 against 215932 at 1e-3; the offsets wrote 37379 and 203522. On
Nyx it wrote 44, 410 and 7062 bytes against the 49, 399 and 5222 of the offsets.

Encoding with the offsets runs the base once and then chooses among the candidates of every region. On one processor thread
of a shared machine `certified` took at most 0.8 s on a 128 x 384 field ($`K = 112`$), 5 s on a mesh of 181,913 values and 7 to
38 s on a block of 1.6 million values, the longest at the finest bound.

### 8.2 Figures from the tests

| Quantity | Value | Source |
|---|---|---|
| `certified` (offsets) over plain Lorenzo, 256 x 256 power-law field (slope -3), block 16, eps 1e-3 of the range, tau 0.01 eps W | 0.9969 (195608 / 196216 bits) | `tests/certify/test_certified.py`, `test_rate_overhead_is_small` |
| The same, the projection, `beta="auto"` | 1.0189 (199928 / 196216 bits; chose 0.02); 1.0189, 1.0253, 1.0319, 1.0471, 1.0634, 1.0836 for fixed beta 0.02, 0.035, 0.05, 0.08, 0.12, 0.16 | `test_rate_overhead_is_recorded_and_bounded` |
| Values refined by the projection with `beta="auto"` on that field | 1 value in 1 region (none at beta 0.035, 0.05, 0.12 and 0.16; 15 values in 6 regions at 0.08) | the same test |

### 8.3 Projection, earlier releases

| Quantity | Value | Source |
|---|---|---|
| The ratio of section 8.2 with release 0.01.000 (no offsets, four box shares) | 1.0468 (205400 / 196216 bits) with beta auto (chose 0.05); 198 values refined in 40 regions | [pull request 2](https://github.com/fsantibanezleal/CAOS_Teselado/pull/2); the refined values were measured by the authors with release 0.01.000 |
| The same ratio with region-level refinement (first design) | 1.1484 (225328 / 196216 bits) | measured by the authors with the development code of release 0.01.000 |
| Turbulent radiative layer case, 36 held-out fields, release 0.01.000, before the anchor | 2.59, 1.37, 1.20 times Lorenzo at eps 1e-2, 1e-3, 1e-4 | measured by the authors with release 0.01.000 |
| Turbulent radiative layer case, 12 held-out fields, release 0.01.002 | 1.073, 1.044, 1.027 times Lorenzo at eps 1e-2, 1e-3, 1e-4; largest error 0.9984 eps, largest integral error 0.9889 tau | [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23) |
| Largest error over eps and largest integral error over tau, release 0.01.000 | 0.993 and 0.888 (256 x 256 field); 0.9997 and 0.9884 (six turbulent fields, anchor) | pull requests [2](https://github.com/fsantibanezleal/CAOS_Teselado/pull/2) and [6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6) |

A probe behind the design of the projection (measured by the authors before release 0.01.000, synthetic 256 x 256 power-law
fields of slopes 5/3 and 3, a mark-and-refine projection at eps = 1e-3 of the range) found 1 to 4 percent of rate overhead
for 16 x 16 and 32 x 32 regions, against about one bit per value for halving the quantization step; at eps = 1e-2 on the
smoother field the overhead reached 30 percent. On the real turbulent radiative layer fields the overhead of the projection
is larger than on the synthetic field, and the measured matrix of the product reports it per case.

## 9. Related work

Each ingredient of the offsets is old; the list says what separates each from them.

| Work | What it guarantees or does | What separates it from the offsets |
|---|---|---|
| Quantization index modulation (Chen and Wornell 2001) | One of several shifted quantizers per block, the index being the message | The index is chosen by the message, and no property of a sum is claimed |
| Offset search per block in video coding (US 6118822) | Tries an offset within a range per block and keeps the cheapest in rate and distortion | No constraint on the block's sum |
| Threshold rounding (Cont and Heidari, arXiv:1501.00014) | One shared rounding threshold keeps an integer total | The grid does not move (the threshold is not subtracted or sent), a value's error reaches a full step, equal weights, and ties can make it fail |
| Matrix rounding and controlled rounding (Doerr et al., arXiv:cs/0604068; Cox et al., Census RR-87/06) | Row, column and total sums within one unit, chosen entry by entry | A separate choice per entry, not one offset per region |
| Sigma-delta quantization (Benedetto, Powell and Yilmaz 2006) | Sequential error feedback keeps partial sums bounded | A decision per sample that depends on its history |
| Dither (Lipshitz, Wannamaker and Vanderkooy 1992) | A random offset shared with the decoder shapes the distribution of the error | No encoder choice, and nothing for a single block's sum |
| Jiao et al. 2022, Section 5.2 (`running-budget`) | Holds a block's regional average by giving each point the bound the remaining budget allows, under a global pointwise bound | The sum is held by shrinking point bounds, not by choosing a phase of the grid |
| QPET (Liu et al. 2025, `restore`) | Holds region quantities by checking after decompression and storing original values | Correction by stored values; the guarantee comes from the final check |
| MGARD quantities of interest (Ainsworth et al. 2019) | Bounds a linear functional by dividing the tolerance by the operator norm | No pointwise bound with the s-norms |
| Compression Safeguards (Tyree et al. 2026) | Safe per-point intervals and corrections for pointwise and stencil quantities, re-checked | Stencil neighbourhoods rather than partition sums with one side value per region; global requirements are not yet supported there |
| RangeRectQuant (Zhang et al., arXiv:2610.36873) | Every axis-aligned rectangle sum within a budget on bounded integer rasters | Coordinated per-pixel rounding; the pixel error is not tightly bounded |

These methods hold regional quantities, several of them with guarantees. In the searches of the authors, which included
the existence of a shift that keeps a sum, sum-preserving and controlled rounding, dither selection, offset search in video
coding and error-bounded compression with conserved averages, we did not find the existence statement of section 3 or a
quantizer offset selected per region to hold a sum. The absence is bounded by those searches.

Sources: `teselado/certify.py` (module and class docstrings, `_offset_specs`, `_offset_values`, `_solve_k1`, `_newton_region`,
`_mark_region`, `_Plan`), `teselado/offsets.py`, `teselado/conserve_baselines.py`, `teselado/learned/project.py`, the tests
under `tests/certify/`, pull requests [2](https://github.com/fsantibanezleal/CAOS_Teselado/pull/2),
[6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6) and [23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23),
[issue 22](https://github.com/fsantibanezleal/CAOS_Teselado/issues/22), and the works of [references.md](references.md).
