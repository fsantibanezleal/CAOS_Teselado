# Certified conservative recovery: theory

The `certified` codec keeps two properties of a reduced field at once, on any error-bounded base codec and on every
decoder platform whose arithmetic differs from the encoder's by at most a declared tolerance:

1. a pointwise bound, $|\hat u_i - u_i| \le \varepsilon$ for every value $i$;
2. the weighted integral of every region $P_k$, $\left|\sum_{i \in P_k} w_i(\hat u_i - u_i)\right| \le \tau$.

The module is `teselado/certify.py`; this page states the method, its solvers and the guarantee with its proof. The
diagram of the box and the projection is [certified_projection.svg](svg/certified_projection.svg).

![A region, its boxes and the projection](svg/certified_projection.svg)

## 1. Why a projection is not enough, and why tightening costs rate

Let $u \in \mathbb{R}^N$ be the field, $w_i > 0$ the quadrature weights of the domain, $P_1, \dots, P_R$ a partition of the
values into regions, and $W_k = \sum_{i \in P_k} w_i$ the weight of region $k$. An error-bounded base codec returns $v^0$
with $|v^0_i - u_i| \le \varepsilon_q$. The region integral of the error, $\sum_{i \in P_k} w_i (v^0_i - u_i)$, can be as
large as $\varepsilon_q W_k$ and has no reason to be small.

Two direct remedies exist in the literature (references 7 to 10 of [references.md](references.md)):

* Project the decoded field onto the integral constraints. The closed form is the equality-constrained least
  squares correction $x = x^0 - W^{-1}G^T(G W^{-1} G^T)^{-1}(G x^0 - b)$, which for one functional per region is a uniform
  shift of $r_k / W_k$ over the region. It restores the integrals and does not bound the shift of any single value, so the
  pointwise bound is lost. The package implements it as `lsq-projection`; in the test
  `test_lsq_projection_keeps_integrals_and_loses_the_pointwise_bound` (in `tests/certify/test_baselines.py`) the maximum
  error on the constructed field is 1.73 times eps (the test asserts more than 1.5) while the integrals stay within tau.
* Tighten the pointwise bound until the integrals follow: every value within $\varepsilon'$ gives a region integral within
  $\varepsilon' W_k$, so $\varepsilon' = \min(\varepsilon, (\tau - \delta W_{\max}) / W_{\max})$. The package implements it
  as `tightened-bound`. The price is the rate of the finer bound. On the 64 x 64 smooth test field of the certified
  tests (eps 1e-3 of the range, tau = 0.01 eps W, block 8) it needs 67496 payload bits against 18448 for `certified`
  (release 0.01.003, `test_tightened_bound_keeps_both_and_costs_more_than_certified` in the same file, which prints both).

The certified recovery keeps the pointwise bound as a hard constraint of the projection (a box) and moves only as much
as the integral requires.

## 2. The construction

Notation: $\varepsilon$ the user's pointwise bound; $\tau$ the integral tolerance; $\beta \in (0,1)$ the share of
$\varepsilon$ given to the projection; $b = \beta\varepsilon$ the box half-width; $\delta$ the decoder tolerance (how far
another platform's $v^0$ or arithmetic may differ); $s$ the arithmetic slack (rounding of the cast to float32 and float64
summation guards, `_slacks`).

**Budget.** The base codec runs at
$$\varepsilon_q = \varepsilon - b - \delta - s \tag{1}$$
so that $|v^0_i - u_i| \le \varepsilon_q$. If $\varepsilon_q \le 0$ the encoder raises `ValueError` naming the box and the
tolerance.

**Targets.** The encoder quantizes the region integrals $m_k = \sum_{i \in P_k} w_i u_i$ with step $2\tau'$:
$$q_k = \operatorname{rint}\!\left(\frac{m_k}{2\tau'}\right), \qquad \hat m_k = 2\tau' q_k, \qquad |\hat m_k - m_k| \le \tau' \tag{2}$$
where $\tau' = \tau - (\delta + s_{\rm int}) W_{\max}$ and $W_{\max} = \max_k W_k$ (`_Plan`). The integer codes $q_k$ go to the
`targets` stream, predicted from the base reconstruction when the base codec is bit exact and from neighbouring regions
otherwise (`target_prediction`). The condition $\tau' > 0$ is checked: $\tau$ must exceed the decoder tolerance times the
largest region weight.

**Projection.** The decoder computes $r_k = \hat m_k - \sum_{i\in P_k} w_i v^0_i$ and the field
$$v_i = v^0_i + \operatorname{clip}(\lambda_k,\,-b_i,\,b_i),\qquad \sum_{i \in P_k} w_i \operatorname{clip}(\lambda_k,-b_i,b_i) = r_k \tag{3}$$
with $b_i = b$ except $b_i = 0$ for escaped values and for values of a region stored exactly. This is the minimizer of
$\tfrac12\sum_i w_i(v_i - v^0_i)^2$ subject to $\sum_{i\in P_k} w_i v_i = \hat m_k$ and $|v_i - v^0_i| \le b_i$: the
Lagrangian of region $k$ is minimized value by value by $v_i - v^0_i = \operatorname{clip}(\lambda_k, -b_i, b_i)$, and
$\lambda_k$ is the multiplier of the integral constraint (the module docstring calls the pair the KKT point).

Writing $g_k(\lambda) = \sum_{i \in P_k} w_i \operatorname{clip}(\lambda, -b_i, b_i)$, the function $g_k$ is nondecreasing,
piecewise linear, equals 0 at 0 and saturates at $\pm B_k$ with $B_k = \sum_{i\in P_k} w_i b_i$. Equation (3) has a root if
and only if $|r_k| \le B_k$, the region is then *feasible*. When $|r_k| > B_k$ the multiplier saturates at the edge of the
box and the integral is not reached; the encoder never sends such a region unrefined (section 4).

## 3. Solvers

### 3.1 One functional per region: an exact vectorised solve

Take $r \ge 0$ (the sign is restored at the end). The root $\mu$ of $\sum_i w_i \min(\mu, b_i) = r$ is found without
iteration. Sort the values of the region by $b_i$ ascending, and let $f(\mu) = \sum_i w_i \min(\mu, b_i)$. At the breakpoint
$b_{(j)}$,
$$f(b_{(j)}) = \sum_{l \le j} w_{(l)} b_{(l)} + b_{(j)} \sum_{l > j} w_{(l)} \tag{4}$$
and $f$ is linear between consecutive breakpoints with slope $\sum_{l > j} w_{(l)}$. The first $j$ with $f(b_{(j)}) \ge r$
holds the root, $\mu = b_{(j-1)} + (r - f(b_{(j-1)})) / \sum_{l \ge j} w_{(l)}$. One `lexsort` by (region, box), one cumulative
sum and one segment search do this for all regions at once (`_solve_k1`); there is no loop over regions or values. A
region whose target is out of reach gets the largest box of the region (saturation).

### 3.2 Three functionals per region: semismooth Newton

With `functionals=3` the constraints are the integral and the two first moments about the weighted centroid. For the
first two coordinates $(x, y)$ of the points and the weighted centroid $(\bar x_k, \bar y_k)$,
$$\phi_i = (1,\; x_i - \bar x_k,\; y_i - \bar y_k)^T, \qquad \sum_{i\in P_k} w_i\,\phi_i\,v_i = \hat m_k \in \mathbb{R}^3 .$$
The decoded field is $v_i = v^0_i + \operatorname{clip}(\phi_i^T\lambda_k, -b_i, b_i)$ with $\lambda_k \in \mathbb{R}^3$ the root
of
$$F(\lambda) = \sum_{i \in P_k} w_i\,\phi_i \operatorname{clip}(\phi_i^T\lambda,-b_i,b_i) - r_k = 0 .$$
$F$ is the gradient of the convex function $\Psi(\lambda) = \sum_i w_i\,\psi_{b_i}(\phi_i^T\lambda) - r_k^T\lambda$, with
$\psi_b(t) = t^2/2$ for $|t| \le b$ and $b|t| - b^2/2$ otherwise (a Huber function), which follows from minimizing the
Lagrangian over each $v_i$ (derivation from the KKT conditions above); so the root is the minimizer of a convex function.
`_newton_region` iterates
$$\lambda \leftarrow \lambda - \alpha\,J^{-1}F(\lambda), \qquad J = \sum_{i:\,|\phi_i^T\lambda| < b_i} w_i\,\phi_i\phi_i^T + 10^{-12} W_k I,$$
with $\alpha$ found by Armijo backtracking (factor 1/2, floor $10^{-10}$, constant $10^{-4}$) on the scaled residual
$\max_j |F_j| / \sum_i w_i b_i |\phi_{ij}|$, at most 50 iterations and a scaled tolerance of $10^{-12}$. The moment
tolerances are $\tau' L_k$ with
$$L_k = \sqrt{\frac{\sum_{i \in P_k} w_i\left((x_i-\bar x_k)^2 + (y_i - \bar y_k)^2\right)}{W_k}}$$
the weighted radius of the region (1 when the region is a single point), and the three functionals are quantized with steps
$2\tau'$, $2\tau' L_k$, $2\tau' L_k$.

The torch decoder platform (`teselado.learned.project.project_torch`) implements both solves in float64 with the same
constants; the K = 1 solve uses two stable sorts and `torch.segment_reduce` over a stable label order, so it is
deterministic on CUDA (no atomics).

## 4. Feasibility and refinement

A region is accepted when it is feasible with a margin of $\delta$ on every box:
$$|r_k| \le \sum_{i \in P_k} w_i \max(b_i - \delta, 0) \tag{5}$$
(`feasible`; for K = 3 the semismooth solve with the reduced boxes must reach a scaled residual of $10^{-9}$). The encoder
also accepts a K = 1 region whose integral $\sum w_i v^0_i$ is already within $\tau'$ of the true one, since the projection
moves the integral from $\sum w_i v^0_i$ towards $\hat m_k$ and never past it; this only avoids needless refinement, the
final verification decides.

An infeasible region is refined:

* **K = 1, value-level marked refinement** (`_mark_region`). Let $e_i = u_i - v^0_i$. Among the values with
  $\operatorname{sign}(e_i) = \operatorname{sign}(r_k)$ and $b_i > 0$, in decreasing order of $w_i|e_i|$, the encoder
  re-codes the fewest that make the region feasible (or bring its integral within $\tau'$): each at level $\ell$ means the
  residual $e_i$ quantized with step $2\varepsilon_q / 4^{\ell}$, so its error is at most $\varepsilon_q / 4^{\ell}$ and it keeps
  its box. Level 1 is tried first, then levels 2 and 3 on the same candidates.
* **Exact storage, level 4.** A region that no level makes feasible stores its values exactly (box 0, raw values after the
  escape coder's layout).
* **K = 3, region-level.** No sign rule exists for three functionals, so whole regions are refined at rising levels (each
  pass raises the level of some infeasible region; at most four passes).

The refined values cost positions (gaps between refined values of a region, `refine.positions`) and codes
(`refine.residual`). Before returning, the encoder decodes in the same process and checks the bound at every value and the
tolerance of every functional of every region (`_verify`); a violation raises `RuntimeError` naming it.

## 5. The mean anchor

On a field with a near-constant background, the base codec's errors are frozen at a bias (Lorenzo predicts the first value
as 0, so a constant background decodes with an error near the bound on all its values), and every region integral is then
off by a multiple of the tolerance (measured in [pull request 6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6):
about 49 tolerances per 16 x 16 block on a turbulent radiative layer field). The `anchor` parameter fixes this:

$$a_k = \operatorname{rint}\!\left(\frac{\bar u_k}{2b}\right), \qquad A_i = 2b\,a_k \ (i \in P_k), \qquad \bar u_k = \frac{1}{W_k}\sum_{i\in P_k} w_i u_i \tag{6}$$

The description first carries $a_k$ (stream `anchor`, predicted by the Lorenzo difference over the block grid when the
regions are grid blocks, by the previous region otherwise). The base codec then codes $u - A$ in float64 at $\varepsilon_q$,
and the decoder rebuilds $v^0 = A + \text{decode}(\text{base})$. The anchor adds back exactly what the base was given to
subtract, so the base's bound is the bound of $v^0$. `anchor="auto"` (default) encodes with and without the anchor for
every box share and keeps the smaller description, a tie keeping `none`. The decoder reads a description without `anchor`
as `none` and refuses a header that says `auto`.

Measured effect with release 0.01.000, before region grid offsets
([pull request 6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6); six held-out fields of the turbulent radiative
layer case, median rate as a multiple of plain Lorenzo's rate at eps = 1e-2, 1e-3, 1e-4 of the range): 2.438, 1.477 and
1.338 without the anchor, 1.419, 1.189 and 1.080 with it; largest error 0.9997 eps, largest integral error 0.9884 tau. There
is an information floor at the loosest bound: the integrals at tau = 0.01 eps W cost about 11 bits per region when coded in
full, 8.7 percent of Lorenzo's rate at eps = 1e-2 on those fields (measured by the authors with release 0.01.000).

## 5.1 Region grid offsets

A base that quantizes values on a uniform grid (`Codec.value_grid`; `lorenzo` does) reconstructs $v^0_i = s\,\operatorname{rint}(u_i/s)$
with $s = 2\varepsilon_q$. Its error $e_i = v^0_i - u_i$ lies in $[-s/2, s/2]$ at every value, but on a smooth field the
errors of neighbouring values are not independent: the field moves by less than one grid step across a region, so most of
the region's values round the same way and the weighted region mean $E_k = \sum_{i\in P_k} w_i e_i$ is far from zero. The
region is feasible only when $|r_k| \le \sum_{i\in P_k} w_i b$, that is when the mean error is inside the box $b = \beta\varepsilon$
(section 4); with independent errors a region would fail that test about 2 percent of the time at $\beta = 0.08$, with correlated
rounding most regions fail and are refined, and the refinement streams are most of the overhead of the recovery.

The `offsets` parameter shifts the grid of every region. For $K$ offsets and the field after the anchor $u^1 = u - A$ (or $u$),

$$o_j = \frac{j\,s}{K}, \qquad e^{(j)}_i = s\,\operatorname{rint}\!\left(\frac{u^1_i - o_j}{s}\right) + o_j - u^1_i, \qquad E_{kj} = \sum_{i\in P_k} w_i\,e^{(j)}_i, \qquad j_k = \arg\min_j |E_{kj}| \tag{7}$$

(the smallest $j$ on a tie), $O_i = o_{j_k}$ for $i \in P_k$. The base codes $u^1 - O$ at $\varepsilon_q$, the decoder rebuilds
$v^0 = A + O + \text{decode}(\text{base})$, and the indices $j_k$ travel in the `offsets` stream (static ANS over the $R$
symbols, at most $\log_2 K$ bits a region before entropy coding; absent when $K = 1$). Shifting the grid changes which of the
$K$ translates of the rounding the region sees, so the region mean error is at most about $s/(2K)$ in the best case instead
of an arbitrary value in $[-s/2, s/2]$.

Why the pointwise bound still holds. The base is a $\varepsilon_q$-bounded codec of the field it is given, $u^1 - O$, so
$|\text{decode}_i - (u^1_i - O_i)| \le \varepsilon_q$; adding $O_i$ back gives $|v^0_i - u_i| \le \varepsilon_q$ with no
change of the argument of section 6 (the box, the clip and $\delta$ are untouched). The only new term is the float64
addition of $O$, one more rounding of the size of the arithmetic guard that `_slacks` already reserves (eight times
$2^{-52}$ times the magnitude); a test with values just below $2^{10}$, $2^{20}$ and $2^{30}$ and $\varepsilon$ of 300 to 3000
float spacings checks that the verified bound holds, so the guard is unchanged. The encoder verifies the bound and every
integral in process as before. Only the zeroth moment (the weighted sum) is minimized when `functionals=3`; the first moments
are left to the box and the refinement.

Choice of $K$. `offsets="auto"` tries $K = 1$ and $K = 16$ inside every box share and anchor trial, $K = 1$ first, and keeps
the fewest payload bits, a tie keeping the description of the release before offsets existed. The box shares of
`beta="auto"` are 0.02, 0.035, 0.05, 0.08, 0.12 and 0.16: without offsets the choice sat at the top of the old grid (0.08)
on 35, 33 and 26 of 36 held-out turbulent radiative layer fields at eps = 1e-2, 1e-3 and 1e-4 of the range (measured by the
authors with release 0.01.001), so the grid was widened. A base without a value grid (`tessellation`, `sz3`) has no uniform
grid to shift: `"auto"` means $K = 1$ there and an explicit $K > 1$ raises `ValueError`.

Measured effect, turbulent radiative layer case (held-out fields of 128 x 384, regions of 16 x 16, $\tau = 0.01\,\varepsilon$
per unit weight, Lorenzo base).

* The cause, at $\beta = 0.08$: 90, 71 and 59 percent of the regions had a base mean error above the box at eps = 1e-2, 1e-3
  and 1e-4 of the range, where independent rounding errors would give 2 percent
  ([issue 22](https://github.com/fsantibanezleal/CAOS_Teselado/issues/22), 12 held-out fields, release 0.01.001). With 16
  offsets the share was 0 percent (measured by the authors with release 0.01.001 on the same fields).
* Before offsets (release 0.01.001, anchor and beta `auto`), the rate as a multiple of plain Lorenzo's was 1.480, 1.184 and
  1.094 on 12 held-out fields ([pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23)). A first run
  with the offsets chosen outside the codec, at $\beta = 0.08$, gave 1.103, 1.045 and 1.033 (measured by the authors with
  release 0.01.001, 12 held-out fields).
* With offsets (release 0.01.002, all parameters `"auto"`, 12 held-out fields,
  [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23)): 1.073, 1.044 and 1.027, against 1.361, 1.109
  and 1.085 with `offsets=1` and the wider beta grid; largest error 0.9984 eps and largest integral error 0.9889 tau; median
  encode 0.66 s a field (0.36 s without offsets).

## 6. The guarantee and its proof

**Theorem.** Let the base codec satisfy $|v^0_i - u_i| \le \varepsilon_q$ on the encoder, with escaped and exact values
reproduced exactly ($b_i = 0$ there). Let a decoder platform compute a base reconstruction $\tilde v^0$ with
$|\tilde v^0_i - v^0_i| \le \delta$ and any multiplier $\tilde\lambda_k$ (a real number, however obtained), and output
$\tilde v_i = \tilde v^0_i + \operatorname{clip}(\tilde\lambda_k, -b_i, b_i)$. Then:

(a) $|\tilde v_i - u_i| \le \varepsilon$ for every $i$ (the cast to the source dtype is covered by the slack $s$);

(b) if every region is feasible with margin $\delta$ in the sense of (5), and the platform's multiplier solves the
region's equation to the solver tolerance, then $\left|\sum_{i\in P_k} w_i(\tilde v_i - u_i)\right| \le \tau$.

*Proof of (a).* By the triangle inequality,
$$|\tilde v_i - u_i| \le |\tilde v_i - \tilde v^0_i| + |\tilde v^0_i - v^0_i| + |v^0_i - u_i| \le b_i + \delta + \varepsilon_q \le b + \delta + \varepsilon_q = \varepsilon - s \le \varepsilon,$$
where the first term is at most $b_i$ because the output of $\operatorname{clip}(\cdot, -b_i, b_i)$ lies in $[-b_i, b_i]$ whatever its
argument, and the last equality is (1). The step holds for every $\tilde\lambda_k$, which is why the pointwise bound does
not depend on how a platform computes the multiplier. $\square$

*Proof of (b).* The platform's right-hand side is $\tilde r_k = \hat m_k - \sum w_i\tilde v^0_i$ and
$|\tilde r_k - r_k| \le \delta W_k$, so (5) gives $|\tilde r_k| \le \sum_i w_i b_i$ (the margin $\delta$ on every box absorbs the
shift of the right-hand side): the equation (3) of the platform has a root. A multiplier solving it to the solver tolerance
gives $\sum_{i\in P_k} w_i \tilde v_i = \hat m_k$ up to that tolerance, hence
$\left|\sum w_i(\tilde v_i - u_i)\right| \le |\hat m_k - m_k| + \text{tolerance} \le \tau' + (\delta + s_{\rm int}) W_{\max} = \tau$ by (2). The
guards $s_{\rm int}$ are in the definition of $\tau'$ to absorb the float arithmetic of the sums. $\square$

Where a decoder differs from the encoder by more than $\delta$ in $v^0$ (a learned base on another device), statement (a)
needs $\delta$ replaced by the measured difference; the documented position is that a learned base decodes on the CPU,
and the guarantee across platforms is the guarantee of the projection given $v^0$ (see
[architecture.md](architecture.md), decoder platforms).

**Tolerance for the moments** (K = 3): statement (b) holds per functional with $\tau' L_k$ in place of $\tau'$ for the two
moments.

## 7. Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `base`, `base_params` | `lorenzo`, `{"order": 1}` | Any registered error-bounded codec |
| `beta` | `"auto"` | Share of eps given to the box. A number fixes it. `"auto"` encodes at 0.02, 0.035, 0.05, 0.08, 0.12 and 0.16 and keeps the fewest payload bits |
| `anchor` | `"auto"` | `none`, `means` or `auto` (section 5) |
| `offsets` | `"auto"` | 1, 2, 4, 8, 16, 32 or `auto` (section 5.1): the grid offsets a region chooses among on a value-grid base; `auto` tries 1 and 16 there, 1 elsewhere |
| `regions` | `blocks` | `blocks`, `leaves` (the same request) or `given` (caller labels, stored as `labels_sha256`) |
| `block` | 16 | Cells per axis of a region block, or `block * block` points per k-d leaf |
| `functionals` | 1 | 1 (the integral) or 3 (the integral and two moments) |
| `target_prediction` | `base` if the base class is `bit_exact_decode`, else `neighbors` | How the target codes are predicted |
| `delta` | `min(1e-6 * range, 1e-3 * eps)` | The decoder tolerance. The default was `min(1e-6 range, 0.01 eps)` in the first design; at eps = 1e-4 of the range and tau = 0.01 eps W it left no integral tolerance ($\tau' = \tau - \delta W = 0$) |

`encode(values, domain, eps, *, tau, delta=None, eps_rel=None, value_range=None, labels=None)` needs `tau`; `decode` needs
`labels` for `given` regions.

## 8. Measured cost

Rows without a release are those of release 0.01.003.

| Quantity | Value | Source |
|---|---|---|
| Rate of `certified` over plain Lorenzo, 256 x 256 power-law field (slope -3), block 16, eps 1e-3 of the range, tau 0.01 eps W | 1.0189 (199928 / 196216 bits) with beta auto (chose 0.02); 1.0189, 1.0253, 1.0319, 1.0471, 1.0634, 1.0836 for fixed beta 0.02, 0.035, 0.05, 0.08, 0.12, 0.16 | `tests/certify/test_certified.py`, `test_rate_overhead_is_recorded_and_bounded` |
| Values refined with `beta="auto"` on that field | 1 value in 1 region (none at beta 0.035, 0.05, 0.12 and 0.16; 15 values in 6 regions at 0.08) | the same test |
| The same ratio with release 0.01.000 (no offsets, four box shares) | 1.0468 (205400 / 196216 bits) with beta auto (chose 0.05); 198 values refined in 40 regions | [pull request 2](https://github.com/fsantibanezleal/CAOS_Teselado/pull/2); the refined values were measured by the authors with release 0.01.000 |
| The same ratio with region-level refinement (first design) | 1.1484 (225328 / 196216 bits) | measured by the authors with the development code of release 0.01.000 |
| Turbulent radiative layer case, 36 held-out fields, release 0.01.000, before the anchor | 2.59, 1.37, 1.20 times Lorenzo at eps 1e-2, 1e-3, 1e-4 | measured by the authors with release 0.01.000 |
| Turbulent radiative layer case, 12 held-out fields, release 0.01.002 | 1.073, 1.044, 1.027 times Lorenzo at eps 1e-2, 1e-3, 1e-4; largest error 0.9984 eps, largest integral error 0.9889 tau | [pull request 23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23) |
| Largest error over eps and largest integral error over tau, release 0.01.000 | 0.993 and 0.888 (256 x 256 field); 0.9997 and 0.9884 (six turbulent fields, anchor) | pull requests [2](https://github.com/fsantibanezleal/CAOS_Teselado/pull/2) and [6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6) |

A probe behind the design (measured by the authors before release 0.01.000, synthetic 256 x 256 power-law fields of slopes
5/3 and 3, a mark-and-refine projection at eps = 1e-3 of the range) found 1 to 4 percent of rate overhead for 16 x 16 and
32 x 32 regions, against about one bit per value for halving the quantization step; at eps = 1e-2 on the smoother field the
overhead reached 30 percent. On the real turbulent radiative layer fields the overhead is larger than on the synthetic field
of the first row, and the measured matrix of the product reports it per case.

Sources: `teselado/certify.py` (module and class docstrings, `_solve_k1`, `_newton_region`, `_mark_region`, `_Plan`),
`teselado/conserve_baselines.py`, `teselado/learned/project.py`, the tests under `tests/certify/`, pull requests
[2](https://github.com/fsantibanezleal/CAOS_Teselado/pull/2), [6](https://github.com/fsantibanezleal/CAOS_Teselado/pull/6)
and [23](https://github.com/fsantibanezleal/CAOS_Teselado/pull/23),
[issue 22](https://github.com/fsantibanezleal/CAOS_Teselado/issues/22).
