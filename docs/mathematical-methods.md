# Mathematical Methods

This page gives the working mathematical specification for the production
OrthoGLMM workflow. It is written to match the current CLI behavior rather than
older prototype notebooks.

## Workflow DAG

```mermaid
flowchart TB
    A[Species list] --> P[Prepare]
    B[Phylogeny] --> P
    C[Phenotypes] --> P
    D[Gene data] --> P
    P --> S[Solver]
    S --> R[Raw stats]
    R --> C1[Calibration]
    P --> C1
    E[Species tree] --> C1
    C1 --> Q[Calibrated stats]
    Q --> V[Verification]
    Q --> N[Node scan]
    Q --> T[Sequence triage]
```

The primary claim comes from the calibrated genome-content scan. Internal-node
and sequence-triage outputs are follow-up layers with separate interpretations.

## Notation

Let \(n\) be the number of species retained for a phenotype. For species
\(i = 1,\ldots,n\):

- \(t_i\) is the phenotype or trait-state predictor.
- \(x_{ig}\) is the orthogroup count for orthogroup \(g\).
- \(C_i\) is an optional row vector of covariates.
- \(P\) is the phylogenetic covariance matrix aligned to the retained species.

The solver uses a blended covariance

\[
P_{\rho} = (1 - \rho)P + \rho I,
\]

where `--auto-rho` chooses the smallest \(\rho\) that reaches the configured
effective sample-size threshold, then applies the safety margin used by the
CLI. The same \(\rho\) is reused during calibration.

## Test Modes

Each orthogroup can contribute two genome-content tests.

### Presence/Absence

\[
a_{ig} = \mathbf{1}(x_{ig} > 0)
\]

Presence/absence is fitted with a Bernoulli phylogenetic GLMM using the
orthogroup presence state as the response and the trait as the focal predictor:

\[
a_{ig} \sim \mathrm{Bernoulli}(p_{ig})
\]

\[
\mathrm{logit}(p_{ig}) = \alpha_g + \beta_g t_i + C_i\gamma_g + u_i
\]

\[
u \sim \mathcal{N}(0, \sigma^2 P_{\rho})
\]

The focal coefficient \(\beta_g\) tests enrichment or depletion of orthogroup
presence in trait-positive lineages. It uses a near-zero focal ridge guard so
sparse or separated binary response signals remain estimable without crushing
true clade-scale effects.

### Copy Number

Copy number uses the raw count \(x_{ig}\), but the response is handled through
the continuous deterministic solver path after rank-inverse-normal
transformation:

\[
\tilde{x}_{ig} =
\Phi^{-1}\left(\frac{\mathrm{rank}(x_{ig}) - 0.5}{n}\right).
\]

The fitted model again uses the trait as the focal predictor and the
orthogroup-derived quantity as the response:

\[
\tilde{x}_{ig} = \alpha_g + \beta_g t_i + C_i\gamma_g + u_i + \epsilon_i
\]

\[
u \sim \mathcal{N}(0, \sigma^2 P_{\rho}),\qquad
\epsilon_i \sim \mathcal{N}(0, \tau^2).
\]

Copy-number mode is also used as a continuous-response system control for the
calibration machinery.

## Wald Statistic

For each orthogroup and test mode, the solver reports:

\[
Z_g = \frac{\hat{\beta}_g}{\widehat{\mathrm{SE}}(\hat{\beta}_g)}.
\]

Raw two-sided Wald p-values are computed from the standard normal reference,
but they are not treated as final inference:

\[
p^{raw}_g = 2\left(1 - \Phi(|Z_g|)\right).
\]

Final inference uses solver-rerun empirical calibration.

## Solver-Rerun Calibration

```mermaid
flowchart TB
    O[Observed trait t] --> Keep[Keep fixed]
    P[Covariance + covariates] --> Keep
    G[OG response vectors] --> Shuffle[Clade shuffle]
    Tree[Species tree] --> Blocks[Clade blocks]
    Blocks --> Shuffle
    Keep --> FitNull[Refit solver]
    Shuffle --> FitNull
    FitNull --> NullZ[Null Z]
    ObsZ[Observed Z] --> Empirical[Empirical calibrated p]
    NullZ --> Empirical
```

For highly structured binary traits, the production null scheme is
`fixed_trait_clade`. It holds the observed phenotype and covariates fixed, then
clade-shuffles representative orthogroup response vectors within species-tree
blocks.
For null replicate \(b\), the same deterministic solver gives
\(Z^{(b)}_{g,m}\), where \(m\) is the test mode.

The empirical calibrated p-value is:

\[
p^{cal}_{g,m} =
\frac{1 + \sum_b \mathbf{1}\{|Z^{(b)}_{m}| \ge |Z_{g,m}|\}}
{B_m + 1}.
\]

Calibration is mode-aware. Presence/absence uses representative prevalence
bins. Copy-number uses the global copy-number null pool in the validated hybrid
workflow because matched copy-number bins were over-conservative in v1
validation.

Benjamini-Hochberg FDR is applied to calibrated p-values within the reported
result set:

\[
q_i = \min_{j \ge i}\left(\frac{m}{j}p_{(j)}\right),
\]

after sorting p-values as \(p_{(1)} \le \cdots \le p_{(m)}\).

## Calibration QC

The primary distribution-shape statistic is the Kolmogorov-Smirnov distance:

\[
D = \sup_t \left|F_{cal}(t) - t\right|.
\]

Tail inflation is summarized as:

\[
\lambda_{90} =
\frac{Q_{0.90}(Z^2_{obs})}{Q_{0.90}(\chi^2_1)}.
\]

For highly structured binary traits, median \(\lambda_{GC}\) is descriptive
only. The production handoff emphasizes KS D, empirical p-value floor
occupancy, QQ morphology, copy-number \(\lambda_{GC}\), and trait-class-aware
interpretation of \(\lambda_{90}\).

## Internal-Node Scan

For a gene-tree internal node \(v\), define:

\[
z_{iv} =
\begin{cases}
1 & \text{species } i \text{ descends from node } v,\\
0 & \text{otherwise}.
\end{cases}
\]

The node model is:

\[
\mathrm{logit}(p_i) = \alpha + \beta_v z_{iv} + C_i\gamma + u_i
\]

\[
u \sim \mathcal{N}(0, \sigma^2 P_{\rho}).
\]

Eligible nodes are filtered by minimum clade size, outgroup size, and total
positive count. Perfect separation is allowed; penalization keeps the estimate
finite.

For orthogroup \(g\), the observed scan statistic is the maximum absolute node
statistic:

\[
T_g = \max_{v \in \mathcal{V}_g} |Z_v|.
\]

Null scans repeat the same candidate-screening and fitting steps after
clade-shuffling node-membership vectors. The scan-adjusted p-value is:

\[
p^{scan}_g =
\frac{1 + \sum_{b=1}^{B}\mathbf{1}\{T^{(b)}_g \ge T_g\}}{B + 1}.
\]

Stepwise convergence is greedy: accept the best significant node, hold it fixed
as a covariate, and scan only remaining disjoint nodes. The tool does not test
artificial combinations of unrelated clades.

## Sequence Follow-Up Triage

```mermaid
flowchart TB
    A[OG] --> B{Near single copy?}
    B -- no --> X[Audit only]
    B -- yes --> C{Length safe?}
    C -- no --> Y[Alignment risk]
    C -- yes --> D[RER tests]
    D --> E[Terminal/path]
    D --> F[Stem clade]
    E --> G[Sequence-model target]
    F --> G
```

For species \(i\), the relative evolutionary rate is:

\[
RER_i =
\frac{BL^{gene}_i}{BL^{species}_i + \epsilon}.
\]

The terminal/path RER test compares trait-positive and trait-negative species:

\[
H_A: RER_{positive} > RER_{negative}.
\]

The implementation uses a one-sided Mann-Whitney U test and applies FDR across
orthogroups that reach the rate-test gate. This is a prioritization statistic,
not a codon-model or amino-acid convergence claim. Candidates should be routed
to sequence-evolution tools such as HyPhy, PAML, BUSTED/aBSREL-style tests, or
other appropriate comparative sequence models.
