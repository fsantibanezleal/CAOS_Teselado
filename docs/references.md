# References

Every reference below is a published work that a method, a coder, a network component or a measurement protocol of
`teselado` rests on. Each entry has a short description of what the work contributes, in our words, and the identifier
(DOI or arXiv id) as the research dossiers of the product recorded it on 2026-12-18. Where a record could not be opened
the entry says so (UNVERIFIED). A title is given only where the sources record it; an entry without a title carries the
identifier, which resolves to the work.

The list is grouped by the part of the package it supports. The theory pages cite these entries by author and year:
[certified recovery](certified_recovery_theory.md), [tessellation](tessellation_theory.md), [codecs](codecs.md).

## Error-bounded prediction and transform codecs

1. Tao, Di, Chen and Cappello (2017). *Significantly Improving Lossy Compression for Scientific Data Sets Based on
   Multidimensional Prediction and Error-Controlled Quantization.* IEEE IPDPS 2017. arXiv:1706.03791,
   https://arxiv.org/abs/1706.03791. Predicts each value from already decoded neighbours and quantizes the prediction
   residual into bins of width 2 eps, which makes the pointwise error at most eps because the encoder and the decoder
   predict from the same numbers. The `lorenzo` codec and the dual quantization of `teselado.quantize` follow this
   structure.
2. Liang et al. (2022). *SZ3: A Modular Framework for Composing Prediction-Based Error-Bounded
   Lossy Compressors.* IEEE Transactions on Big Data. arXiv:2111.02925, https://arxiv.org/abs/2111.02925. Composes a
   preprocessor, a predictor (Lorenzo or interpolation), a quantizer, an encoder and a lossless stage. The `sz3` codec
   calls this compressor through its Python binding.
3. Lindstrom (2014). *Fixed-Rate Compressed Floating-Point Arrays.* IEEE Transactions on Visualization and Computer
   Graphics 20(12). DOI 10.1109/TVCG.2014.2346458. Block transform coding of floating-point arrays; its fixed-accuracy
   mode is a conservative a-priori bound, not a tight one, which the `zfp` codec reports as measured. The author list
   is as the product SDD records it.
4. Li, Lindstrom and Clyne (2023). *Lossy Scientific Data Compression With SPERR.* IEEE IPDPS 2023.
   DOI 10.1109/IPDPS54959.2023.00104. A CDF 9/7 wavelet transform with SPECK coding and an explicit outlier coder that
   brings every value within the tolerance. Used by the `sperr` codec through the HDF5 filter.
5. Ballester-Ripoll, Lindstrom and Pajarola (2020). *TTHRESH: Tensor Compression for Multidimensional Visual Data.*
   IEEE TVCG 26(9). arXiv:1806.05952, https://arxiv.org/abs/1806.05952. A Tucker model whose error control is on the
   global l2 error only; cited to state why a pointwise guarantee is not universal among transform codecs.
6. Gong et al. (2023). *MGARD: A multigrid framework for high-performance, error-controlled data compression and
   refactoring.* SoftwareX 24:101590. arXiv:2401.05994, https://arxiv.org/abs/2401.05994. Bounds the L2, L-infinity and
   s-norm errors and, for a linear quantity of interest, divides the tolerance by the operator norm of the functional.

## Derived quantities and constraints

7. Gong et al. (2022). *Maintaining trust in reduction: preserving the accuracy of quantities of interest for lossy
   compression.* DOI 10.1007/978-3-030-96498-6_2. Reports that raw-data error bounds alone did not keep a derived
   density within tolerance, the motivation for a recovery that states its integrals.
8. Lee, Gong, Choi, Banerjee, Klasky, Ranka and Rangarajan (2022). *Error-Bounded Learned Scientific Data Compression
   with Preservation of Derived Quantities.* Applied Sciences 12(13):6718. DOI 10.3390/app12136718. A constrained
   correction kept derived quantities within a normalized error of 1e-3 while the primary error rose by 9 to 10
   percent.
9. Hansen, Maddix, Alizadeh, Gupta and Mahoney (2023). ProbConserv. ICML 2023. arXiv:2302.11002, https://arxiv.org/abs/2302.11002. The conservation update
   mu - Sigma G^T (sigma^2 I + G Sigma G^T)^-1 (G mu - b) tends to the equality-constrained least-squares minimizer as
   sigma goes to 0; this is the closed form behind the `lsq-projection` baseline.
10. Jiao et al. (2023). Quantity-of-interest preserving error-bounded compression, PVLDB 16,
    https://www.vldb.org/pvldb/vol16/p697-liang.pdf. Derives pointwise bounds from the tolerance of a quantity of
    interest. The `tightened-bound` baseline is the simplest instance. The author attribution follows the product SDD;
    the file name of the URL reads `liang` (UNVERIFIED which is correct).
11. Zhang and Shu (2010). The scaling limiter. DOI 10.1016/j.jcp.2009.12.030. The scaling limiter keeps a cell
    average and brings every value within bounds, the closest published relative of keeping an integral while
    limiting the values. The title is not recorded in the sources (UNVERIFIED); the DOI is.
12. Cavoretto et al. (2016). Partition-of-unity interpolation, arXiv:1607.03278, https://arxiv.org/abs/1607.03278.
    Blending with nonnegative weights that sum to one cannot exceed the worst local error, a limit on any blending of
    overlapping patches. The title and the full author list are not recorded in the sources (UNVERIFIED).

## Discrete representations and learned components

13. van den Oord, Vinyals and Kavukcuoglu (2017). The VQ-VAE. arXiv:1711.00937,
    https://arxiv.org/abs/1711.00937. A discrete latent with a codebook, a commitment loss and an exponential moving
    average update: the `vqvae` codec.
14. Mentzer, Minnen, Agustsson and Tschannen (2023). Finite scalar quantization. arXiv:2309.15505, https://arxiv.org/abs/2309.15505. Each latent channel is bounded and rounded to a fixed number of
    levels, so there is no codebook and no collapse: the `fsq`, `rfsq`, `set-field` and `tessellation` codecs.
15. Zeghidour et al. (2021). The SoundStream residual quantizer. arXiv:2107.03312, https://arxiv.org/abs/2107.03312. Residual vector quantization codes the remaining error level by
    level, so every prefix of the levels decodes: the residual stages of `rfsq` and `tessellation`.
16. Liu et al. (2021). AE-SZ. arXiv:2105.11730, https://arxiv.org/abs/2105.11730. Chooses per block between an autoencoder prediction and the
    Lorenzo prediction and quantizes the residual into bins of width 2 eps: the `ae-predictor` codec.
17. Tancik et al. (2020). Random Fourier features of a coordinate. arXiv:2006.10739, https://arxiv.org/abs/2006.10739. Random Fourier features of a coordinate: the input encoding of
    the set encoder and the sine decoder.
18. Sitzmann et al. (2020). SIREN. arXiv:2006.09661, https://arxiv.org/abs/2006.09661. Sine activations with the omega_0 = 30
    initialization: the decoder of `set-field` and `tessellation`.
19. Perez et al. (2018). FiLM. arXiv:1709.07871, https://arxiv.org/abs/1709.07871. Conditioning by a per-feature scale and shift computed from the
    conditioning input: the patch code modulates every layer of the decoder.

## Entropy coding, trees and rate-distortion

20. Bamler (2022). Entropy coding with asymmetric numeral systems. arXiv:2201.01741, https://arxiv.org/abs/2201.01741. The coder family implemented by the `constriction` library that
    `teselado.entropy` uses with a static model per stream.
21. Sullivan and Wiegand (1998). *Rate-Distortion Optimization for Video Compression.* IEEE Signal Processing Magazine
    15(6):74-90. DOI 10.1109/79.733497. The Lagrangian J = D + lambda R and the pruning of a coding tree by comparing the cost
    of a node as one unit with the cost of its children. The tessellation cost has no distortion term (the residual
    holds the bound), so it is the rate alone.
22. Burstedde, Wilcox and Ghattas (2011). The p4est forest-of-octrees algorithms. DOI 10.1137/100791634. Morton indexing by bit
    interleaving and 2:1 balance of adaptive octrees: the key of `teselado.tree`.
23. Gray (1984). Vector quantization, IEEE ASSP Magazine 1(2). The generalized Lloyd algorithm with codebook splitting,
    the source of `teselado.quantize.lloyd`. The dossiers cite it as "Gray 1984" and could not open the original papers
    of Linde, Buzo and Gray (1980), Chou, Lookabaugh and Gray (1989) and Sullivan and Baker (1994); the bibliographic
    record here is therefore UNVERIFIED beyond the author, the year and the topic.

## Context and use

24. Cappello et al. (2025). *Lossy compression of scientific data: applications, constraints and requirements.*
    arXiv:2503.20031, https://arxiv.org/abs/2503.20031. The fidelity requirements of climate, combustion, cosmology,
    fusion and seismology users, the framing of the guarantees.
25. Baker et al. (2016). Geoscientific Model Development 9. DOI 10.5194/gmd-9-4381-2016. A requirement framing for
    lossy copies of climate output. The title is not recorded in the sources (UNVERIFIED).
26. Klöwer et al. (2021). *Compressing atmospheric data into its real information content.* Nature Computational
    Science 1. DOI 10.1038/s43588-021-00156-2. A 17-fold reduction keeping 99 percent of the real information of an
    atmospheric composition dataset.
27. Huang and Hoefler (2023). *Compressing multidimensional weather and climate data into neural networks.*
    arXiv:2210.12538, https://arxiv.org/abs/2210.12538. Neural compression with high ratios and no guaranteed maximum
    error.
28. Ohana et al. (2024). *The Well: a large-scale collection of diverse physics simulations for machine learning.*
    arXiv:2412.00568, https://arxiv.org/abs/2412.00568. The source of the turbulent radiative layer fields on which the
    measurements quoted in these pages were taken.
29. Wilcoxon (1945). The signed-rank test. DOI 10.2307/3001968. The
    paired signed-rank test the product uses to compare descriptions on held-out fields.

## Sources of this page

The identifiers come from the research basis table of the product design document
(`docs/design/SDD.md` of the product repository) and from the four research dossiers on established codecs, learned codecs, geometry and constraints, and the executive
context (coordination records, 2026-12-18). The identifiers of the SDD were resolved against the arXiv API and Crossref on
2026-12-18.
