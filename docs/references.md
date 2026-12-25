# References

Every reference below is a published work that a method, a coder, a network component or a measurement protocol of
`teselado` rests on. Each entry has a short description of what the work contributes, in our words, and its identifier
(DOI or arXiv id). Titles, authors and venues were checked against the arXiv API, Crossref and the publisher's PDF on
2026-12-22; entries 30 to 51 were checked against the arXiv API, Crossref, the publisher's or the author's copy and the
project pages on 2026-12-24, entries 52 and 53 against Crossref on the same day.

The list is grouped by the part of the package it supports. The theory pages cite these entries by author and year:
[certified recovery](certified_recovery_theory.md), [tessellation](tessellation_theory.md), [codecs](codecs.md).

## Error-bounded prediction and transform codecs

1. Tao, Di, Chen and Cappello (2017). *Significantly Improving Lossy Compression for Scientific Data Sets Based on
   Multidimensional Prediction and Error-Controlled Quantization.* IEEE IPDPS 2017. arXiv:1706.03791,
   https://arxiv.org/abs/1706.03791. Predicts each value from already decoded neighbours and quantizes the prediction
   residual into bins of width 2 eps, which makes the pointwise error at most eps because the encoder and the decoder
   predict from the same numbers. The `lorenzo` codec follows this structure with the predictor of entry 52 and quantizes
   the values before it predicts, as entry 53 does.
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
    interest. The `tightened-bound` baseline is the simplest instance; `running-budget` follows its Section 5.2.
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

## Conserving quantization and integrals

30. Liu, Jiao, Zhao, Liang, Di and Cappello (2025). *QPET: A Versatile and Portable Quantity-of-Interest-Preservation
    Framework for Error-Bounded Lossy Compression.* PVLDB 18(8):2440-2453. DOI 10.14778/3742728.3742739,
    arXiv:2412.02799, https://arxiv.org/abs/2412.02799. Keeps point-wise and regional quantities by tightening the
    bound and checking; the `restore` baseline follows its Section 5.4.
31. Ainsworth, Tugluk, Whitney and Klasky (2019). *Multilevel Techniques for Compression and Reduction of Scientific
    Data-Quantitative Control of Accuracy in Derived Quantities.* SIAM Journal on Scientific Computing
    41(4):A2146-A2171. DOI 10.1137/18M1208885. Error control of linear quantities derived from a multilevel
    representation.
32. Tyree et al. (2026). *Compression Safeguards: building trust into lossy data compression.* Geoscientific Model
    Development 19(22):11265-11335. DOI 10.5194/gmd-19-11265-2026. Corrects the output of any compressor until stated
    safety requirements hold.
33. Zhang, Wen and Chen (2026). *RangeRectQuant: Compressing Scientific Fields for Every Future Rectangular Sum.*
    arXiv:2610.36873, https://arxiv.org/abs/2610.36873. Bounds the error of every rectangular sum.
34. Chen and Wornell (2001). *Quantization Index Modulation: A Class of Provably Good Methods for Digital Watermarking
    and Information Embedding.* IEEE Transactions on Information Theory 47(4):1423.
    https://dsp-group.mit.edu/wp-content/uploads/2024/11/QuantizationIndexMod.pdf. A family of offset quantizers, the
    offset carrying information.
35. Bist (2000). *Adaptive entropy coding in adaptive quantization framework for video signal coding systems and
    processes.* US patent 6118822, https://patents.google.com/patent/US6118822/en. A choice per block among offsets of
    the quantizer.
36. Cont and Heidari (2014). *Optimal rounding under integer constraints.* arXiv:1501.00014,
    https://arxiv.org/abs/1501.00014. Rounding values so that their sum constraints are kept.
37. Doerr, Friedrich, Klein and Osbild (2006). *Unbiased Matrix Rounding.* arXiv:cs/0604068,
    https://arxiv.org/abs/cs/0604068. Rounding a matrix so that row and column sums are nearly kept.
38. Cox, Fagan, Greenberg and Hemmig (1987). *Research at the Census Bureau into Disclosure Avoidance Technique for
    Tabular Data.* U.S. Census Bureau, SRD Research Report Census/SRD/RR-87/06,
    https://www.census.gov/content/dam/Census/library/working-papers/1987/adrm/rr87-06.pdf. Controlled rounding of
    tables.
39. Benedetto, Powell and Yilmaz (2006). *Sigma-Delta Quantization and Finite Frames.* IEEE Transactions on Information
    Theory 52(5). https://personal.math.ubc.ca/~oyilmaz/preprints/ffsd_BPY1.pdf. Quantization that carries the error
    forward so that linear reconstructions are accurate.
40. Lipshitz, Wannamaker and Vanderkooy (1992). *Quantization and Dither: A Theoretical Survey.* Journal of the Audio
    Engineering Society 40(5):355.
    https://hajim.rochester.edu/ece/sites/zduan/teaching/ece472/reading/Lipshitz_1992.pdf. Offsets drawn at random
    make the quantization error statistically well behaved.

## Coding of residual symbols

41. Matsuda, Ozaki, Umezu and Itoh (2005). *Lossless Coding Using Variable Block-Size Adaptive Prediction Optimized for
    Each Image.* EUSIPCO 2005. DOI 10.5281/zenodo.38993. A class per quadtree leaf, chosen and re-fitted on coded bits.
    The authors' software: https://www.rs.tus.ac.jp/matsuda-lab/matsuda/mrp/index.html.
42. Chou, Lookabaugh and Gray (1989). *Optimal pruning with applications to tree-structured source coding and
    modeling.* IEEE Transactions on Information Theory 35(2):299-315. DOI 10.1109/18.32124. Pruning a tree under a rate.
43. Chou, Lookabaugh and Gray (1989). *Entropy-constrained vector quantization.* IEEE Transactions on Acoustics, Speech,
    and Signal Processing 37(1):31-42. DOI 10.1109/29.17498. Lloyd alternation under an entropy constraint.
44. Jian, Di, Liu, Zhao, Liang, Xu et al. (2024). *CliZ: Optimizing Lossy Compression for Climate Datasets with
    Adaptive Fine-tuned Data Prediction.* IEEE IPDPS 2024, 417-429. DOI 10.1109/IPDPS57955.2024.00044. Two Huffman
    trees and a map of horizontal positions for climate fields.
45. Zern, Massimino and Alakuijala (2024). *WebP Image Format.* RFC 9649. DOI 10.17487/RFC9649. Its lossless bitstream
    has a tile map that picks one of several prefix codes.
46. Wu and Memon (1997). *Context-based, adaptive, lossless image coding.* IEEE Transactions on Communications
    45(4):437-444. DOI 10.1109/26.585919. CALIC: the model of each value chosen from decoded neighbours.
47. Zhu, Ranka and Rangarajan (2026). *Residual Modeling for High-Fidelity Learned Compression of Scientific Data.*
    arXiv:2606.05389, https://arxiv.org/abs/2606.05389. Differences of a learned compressor's quantized residual, under
    a block error target.

## Progressive retrieval under an error bound

48. Liang, Gong, Chen, Whitney, Wan, Liu et al. (2021). *Error-Controlled, Progressive, and Adaptable Retrieval of
    Scientific Data with Multilevel Decomposition.* SC '21, 1-13. DOI 10.1145/3458817.3476179. Bit planes of a multilevel
    decomposition, read in increments that meet successive error bounds.
49. Magri and Lindstrom (2023). *A General Framework for Progressive Data Compression and Retrieval.* IEEE Transactions on
    Visualization and Computer Graphics. DOI 10.1109/TVCG.2023.3327186, arXiv:2308.11759. A sum of components, each coding
    at a smaller tolerance what the previous ones left, over any error-bounded compressor.
50. Wu, Gong, Chen, Liu, Podhorszki, Liang and Klasky (2024). *Error-Controlled Progressive Retrieval of Scientific Data
    under Derivable Quantities of Interest.* SC24, 1-16. DOI 10.1109/SC41406.2024.00092. The control extended to
    quantities derived from the values.
51. Yang, Di, Zhang, Li, Li, Huang et al. (2025). *IPComp: Interpolation Based Progressive Lossy Compression for
    Scientific Applications.* HPDC '25, 1-14. DOI 10.1145/3731545.3731578. Bit planes loaded level by level, with a proven
    bound on the error of those not loaded.

## Origin of the predictor and of dual quantization

52. Ibarria, Lindstrom, Rossignac and Szymczak (2003). *Out-of-core Compression and Decompression of Large n-dimensional
    Scalar Fields.* Computer Graphics Forum 22(3):343-348. DOI 10.1111/1467-8659.00681. The Lorenzo predictor: a value
    predicted from the other corners of its unit cube, the differences the `lorenzo` codec takes along every axis.
53. Tian, Di, Zhao, Rivera, Fulp, Underwood et al. (2020). *cuSZ: An Efficient GPU-Based Error-Bounded Lossy Compression
    Framework for Scientific Data.* PACT '20. DOI 10.1145/3410463.3414624, arXiv:2007.09625. Dual quantization: the
    values are rounded to multiples of 2 eps first and predicted as integers after, so that no prediction waits for a
    reconstructed value. `teselado.quantize.dual_quantize` is its first step.

## Sources of this page

The identifiers are those of the research behind the product (https://github.com/fsantibanezleal/CAOS_Tesela) on
established codecs, learned codecs, geometry and constraints, and the executive context (2026-12-18). The bibliographic
records were resolved against the arXiv API, Crossref and, for entry 10, the PVLDB PDF on 2026-12-22. Entries 30 to 51 are those of the research on
conserving quantization, on the coding of residual symbols and on progressive retrieval, checked on 2026-12-24.
