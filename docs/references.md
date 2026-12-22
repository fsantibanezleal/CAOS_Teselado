# References

Every reference below is a published work that a method, a coder, a network component or a measurement protocol of
`teselado` rests on. Each entry has a short description of what the work contributes, in our words, and its identifier
(DOI or arXiv id). Titles, authors and venues were checked against the arXiv API, Crossref and the publisher's PDF on
2026-12-22.

The list is grouped by the part of the package it supports. The theory pages cite these entries by author and year:
[certified recovery](certified_recovery_theory.md), [tessellation](tessellation_theory.md), [codecs](codecs.md).

## Error-bounded prediction and transform codecs

1. Tao, Di, Chen and Cappello (2017). *Significantly Improving Lossy Compression for Scientific Data Sets Based on
   Multidimensional Prediction and Error-Controlled Quantization.* IEEE IPDPS 2017. arXiv:1706.03791,
   https://arxiv.org/abs/1706.03791. Predicts each value from already decoded neighbours and quantizes the prediction
   residual into bins of width 2 eps, which makes the pointwise error at most eps because the encoder and the decoder
   predict from the same numbers. The `lorenzo` codec and the dual quantization of `teselado.quantize` follow this
   structure.
2. Liang, Zhao, Di, Li, Underwood, Gok et al. (2022). *SZ3: A Modular Framework for Composing Prediction-Based
   Error-Bounded Lossy Compressors.* IEEE Transactions on Big Data. arXiv:2111.02925, https://arxiv.org/abs/2111.02925.
   Composes a preprocessor, a predictor (Lorenzo or interpolation), a quantizer, an encoder and a lossless stage. The
   `sz3` codec calls this compressor through its Python binding.
3. Lindstrom (2014). *Fixed-Rate Compressed Floating-Point Arrays.* IEEE Transactions on Visualization and Computer
   Graphics 20(12):2674-2683. DOI 10.1109/TVCG.2014.2346458. Block transform coding of floating-point arrays; its
   fixed-accuracy mode is a conservative a-priori bound, not a tight one, which the `zfp` codec reports as measured.
4. Li, Lindstrom and Clyne (2023). *Lossy Scientific Data Compression With SPERR.* IEEE IPDPS 2023, 1007-1017.
   DOI 10.1109/IPDPS54959.2023.00104. A CDF 9/7 wavelet transform with SPECK coding and an explicit outlier coder that
   brings every value within the tolerance. Used by the `sperr` codec through the HDF5 filter.
5. Ballester-Ripoll, Lindstrom and Pajarola (2020). *TTHRESH: Tensor Compression for Multidimensional Visual Data.*
   IEEE TVCG 26(9). arXiv:1806.05952, https://arxiv.org/abs/1806.05952. A Tucker model whose error control is on the
   global l2 error only; cited to state why a pointwise guarantee is not universal among transform codecs.
6. Gong, Chen, Whitney, Liang, Reshniak, Banerjee et al. (2023). *MGARD: A multigrid framework for high-performance,
   error-controlled data compression and refactoring.* SoftwareX 24:101590. arXiv:2401.05994,
   https://arxiv.org/abs/2401.05994. Bounds the L2, L-infinity and s-norm errors and, for a linear quantity of
   interest, divides the tolerance by the operator norm of the functional.

## Derived quantities and constraints

7. Gong, Liang, Whitney, Choi, Chen, Wan et al. (2022). *Maintaining Trust in Reduction: Preserving the Accuracy of
   Quantities of Interest for Lossy Compression.* Communications in Computer and Information Science, 22-39.
   DOI 10.1007/978-3-030-96498-6_2. Reports that raw-data error bounds alone did not keep a derived density within
   tolerance, the motivation for a recovery that states its integrals.
8. Lee, Gong, Choi, Banerjee, Klasky, Ranka et al. (2022). *Error-Bounded Learned Scientific Data Compression with
   Preservation of Derived Quantities.* Applied Sciences 12(13):6718. DOI 10.3390/app12136718. A constrained
   correction kept derived quantities within a normalized error of 1e-3 while the primary error rose by 9 to 10
   percent.
9. Hansen, Maddix, Alizadeh, Gupta and Mahoney (2023). *Learning Physical Models that Can Respect Conservation Laws.*
   ICML 2023; Physica D 457 (2024) 133952. arXiv:2302.11002, https://arxiv.org/abs/2302.11002. The conservation update
   mu - Sigma G^T (sigma^2 I + G Sigma G^T)^-1 (G mu - b) tends to the equality-constrained least-squares minimizer as
   sigma goes to 0; this is the closed form behind the `lsq-projection` baseline.
10. Jiao, Di, Guo, Zhao, Tian, Tao, Liang and Cappello (2022). *Toward Quantity-of-Interest Preserving Lossy
    Compression for Scientific Data.* PVLDB 16(4):697-710. DOI 10.14778/3574245.3574255,
    https://www.vldb.org/pvldb/vol16/p697-liang.pdf. Derives pointwise bounds from the tolerance of a quantity of
    interest. The `tightened-bound` baseline is the simplest instance.
11. Zhang and Shu (2010). *On maximum-principle-satisfying high order schemes for scalar conservation laws.* Journal of
    Computational Physics 229(9):3091-3120. DOI 10.1016/j.jcp.2009.12.030. Its scaling limiter keeps a cell average
    and brings every value within bounds, the closest published relative of keeping an integral while limiting the
    values.
12. Cavoretto, De Marchi, De Rossi, Perracchione and Santin (2016). *Partition of unity interpolation using stable
    kernel-based techniques.* arXiv:1607.03278, https://arxiv.org/abs/1607.03278. Blending with nonnegative weights
    that sum to one cannot exceed the worst local error, a limit on any blending of overlapping patches.

## Discrete representations and learned components

13. van den Oord, Vinyals and Kavukcuoglu (2017). *Neural Discrete Representation Learning.*
    arXiv:1711.00937, https://arxiv.org/abs/1711.00937. A discrete latent with a codebook, a commitment loss and an
    exponential moving average update: the `vqvae` codec.
14. Mentzer, Minnen, Agustsson and Tschannen (2023). *Finite Scalar Quantization: VQ-VAE Made Simple.*
    arXiv:2309.15505, https://arxiv.org/abs/2309.15505. Each latent channel is bounded and rounded to a fixed number of
    levels, so there is no codebook and no collapse: the `fsq`, `rfsq`, `set-field` and `tessellation` codecs.
15. Zeghidour, Luebs, Omran, Skoglund and Tagliasacchi (2021). *SoundStream: An End-to-End Neural Audio Codec.*
    arXiv:2107.03312, https://arxiv.org/abs/2107.03312. Residual vector quantization codes the remaining error level by
    level, so every prefix of the levels decodes: the residual stages of `rfsq` and `tessellation`.
16. Liu, Di, Zhao, Jin, Tao, Liang et al. (2021). *Exploring Autoencoder-based Error-bounded Compression for Scientific
    Data.* arXiv:2105.11730, https://arxiv.org/abs/2105.11730. Chooses per block between an autoencoder prediction and
    the Lorenzo prediction and quantizes the residual into bins of width 2 eps: the `ae-predictor` codec.
17. Tancik, Srinivasan, Mildenhall, Fridovich-Keil, Raghavan, Singhal et al. (2020). *Fourier Features Let Networks
    Learn High Frequency Functions in Low Dimensional Domains.* arXiv:2006.10739,
    https://arxiv.org/abs/2006.10739. Random Fourier features of a coordinate: the input encoding of the set encoder and
    the sine decoder.
18. Sitzmann, Martel, Bergman, Lindell and Wetzstein (2020). *Implicit Neural Representations with Periodic Activation
    Functions.* arXiv:2006.09661, https://arxiv.org/abs/2006.09661. Sine activations with the
    omega_0 = 30 initialization: the decoder of `set-field` and `tessellation`.
19. Perez, Strub, de Vries, Dumoulin and Courville (2018). *FiLM: Visual Reasoning with a General Conditioning Layer.*
    AAAI 2018. arXiv:1709.07871, https://arxiv.org/abs/1709.07871. Conditioning by a per-feature scale and shift
    computed from the conditioning input: the patch code modulates every layer of the decoder.

## Entropy coding, trees and rate-distortion

20. Bamler (2022). *Understanding Entropy Coding With Asymmetric Numeral Systems (ANS): a Statistician's Perspective.*
    arXiv:2201.01741, https://arxiv.org/abs/2201.01741. The coder family implemented by the `constriction` library that
    `teselado.entropy` uses with a static model per stream.
21. Sullivan and Wiegand (1998). *Rate-Distortion Optimization for Video Compression.* IEEE Signal Processing Magazine
    15(6):74-90. DOI 10.1109/79.733497. The Lagrangian J = D + lambda R and the pruning of a coding tree by comparing the
    cost of a node as one unit with the cost of its children. The tessellation cost has no distortion term (the residual
    holds the bound), so it is the rate alone.
22. Burstedde, Wilcox and Ghattas (2011). *p4est: Scalable Algorithms for Parallel Adaptive Mesh Refinement on Forests
    of Octrees.* SIAM Journal on Scientific Computing 33(3):1103-1133. DOI 10.1137/100791634. Morton indexing by bit
    interleaving and 2:1 balance of adaptive octrees: the key of `teselado.tree`.
23. Gray (1984). *Vector Quantization.* IEEE ASSP Magazine 1(2):4-29. DOI 10.1109/MASSP.1984.1162229. The survey of the
    generalized Lloyd algorithm with codebook splitting, the source of `teselado.quantize.lloyd`.

## Context and use

24. Cappello, Baker, Bozda, Burtscher, Chard, Di et al. (2025). *Lossy Compression of Scientific Data: Applications
    Constrains and Requirements.* arXiv:2503.20031, https://arxiv.org/abs/2503.20031 (the title as published). The
    fidelity requirements of climate, combustion, cosmology, fusion and seismology users, the framing of the guarantees.
25. Baker, Hammerling, Mickelson, Xu, Stolpe, Naveau et al. (2016). *Evaluating lossy data compression on climate
    simulation data within a large ensemble.* Geoscientific Model Development 9(12):4381-4403.
    DOI 10.5194/gmd-9-4381-2016. A requirement framing for lossy copies of climate output.
26. Klöwer, Razinger, Dominguez, Düben and Palmer (2021). *Compressing atmospheric data into its real information
    content.* Nature Computational Science 1(11):713-724. DOI 10.1038/s43588-021-00156-2. A 17-fold reduction keeping
    99 percent of the real information of an atmospheric composition dataset.
27. Huang and Hoefler (2023). *Compressing multidimensional weather and climate data into neural networks.*
    arXiv:2210.12538, https://arxiv.org/abs/2210.12538. Neural compression with high ratios and no guaranteed maximum
    error.
28. Ohana, McCabe, Meyer, Morel, Agocs, Beneitez et al. (2024). *The Well: a Large-Scale Collection of Diverse Physics
    Simulations for Machine Learning.* NeurIPS 2024 Datasets and Benchmarks. arXiv:2412.00568,
    https://arxiv.org/abs/2412.00568. The source of the turbulent radiative layer fields on which the measurements
    quoted in these pages were taken.
29. Wilcoxon (1945). *Individual Comparisons by Ranking Methods.* Biometrics Bulletin 1(6):80. DOI 10.2307/3001968.
    The paired signed-rank test the product uses to compare descriptions on held-out fields.

## Sources of this page

The identifiers come from the research basis table of the product design document (`docs/design/SDD.md` of the
product repository, https://github.com/fsantibanezleal/CAOS_Tesela) and from the product's research on established
codecs, learned codecs, geometry and constraints, and the executive context (2026-12-18). The bibliographic records were
resolved against the arXiv API, Crossref and, for entry 10, the PVLDB PDF on 2026-12-22.
