# Follow-Up Scans: Internal Nodes and Sequence Triage

The production OrthoGLMM scan is a genome-content test. It asks whether
orthogroup presence/absence or copy number is associated with a phenotype after
phylogenetic calibration. The tools on this page are follow-up layers:

- **Internal node scans** localize a content signal to clades inside an
  orthogroup gene tree.
- **Stepwise convergence scans** ask whether more than one disjoint gene-tree
  clade carries a content signal.
- **Sequence triage** flags near-single-copy, alignment-safe orthogroups whose
  gene-tree rates look phenotype-associated, so they can be routed to sequence
  evolution tools such as HyPhy, PAML, BUSTED/aBSREL-style tests, or convergent
  substitution analyses.

These tools are not replacements for the calibrated genome-wide content scan.
They are designed for interpretation, prioritization, and supplemental
candidate routing.

## Interpretation Boundary

Use these outputs with three distinct claims:

| Tool | What It Supports | What It Does Not Prove |
|---|---|---|
| Content scan | Orthogroup presence/copy-number association after empirical calibration | Amino-acid convergence or positive selection |
| Internal node scan | Which gene-tree clade is enriched for the phenotype | That separate origins should be combined unless they are present as disjoint tested nodes |
| Sequence triage | A ranked handoff list for sequence-evolution follow-up | \(dN/dS\), branch-site selection, or causal sequence convergence |

For example, echolocation is expected to be partially invisible to content
testing for genes such as *Prestin/SLC26A5*: copy number is mostly flat, while
the biology lives in amino-acid substitutions. Recovering *Prestin* in sequence
triage is therefore confirmatory routing, not a new content-discovery claim.

## Internal Node Scan

Run a primary node scan on per-orthogroup gene trees:

```bash
pixi run node-scan \
  --prep-npz prep.npz \
  --gene-tree-glob 'Gene_Trees/*_tree.txt' \
  --species-tree SpeciesTree.tre \
  --out-prefix results/node_scan \
  --workers 8 \
  --worker-threads 1
```

Tree mode is required because node membership comes from internal clades in the
orthogroup gene tree. Matrix-only content runs do not contain the topology
needed for this follow-up.

For reproducibility, use a TOML config for real node scans:

```bash
pixi run node-scan --write-config-template node_scan.toml
pixi run node-scan --config node_scan.toml --dry-run
pixi run node-scan --config node_scan.toml
```

Minimal TOML example:

```toml
[inputs]
prep_npz = "runs/trait/prep.npz"
orthofinder_results = "Results_May11"
species_tree = "inputs/species_tree.nwk"

[outputs]
outdir = "node_scan"

[scan]
node_null_task = "full"
node_null_perms = 200
min_clade_size = 3
min_out_size = 10
min_total_positives = 2
run_stepwise = true

[performance]
workers = 8
worker_threads = 1
pad_length = 89
node_prefilter_topk = 128
node_screen_topk = 16
node_screen_pad_nodes = 128
```

When `orthofinder_results` is provided, the CLI discovers standard per-OG
`Resolved_Gene_Trees` or `Gene_Trees` paths. When `outdir` is provided, it
fills a standard `out_prefix` for the selected `node_null_task`, such as
`node_scan/node_scan`, `node_scan/node_observed`, or
`node_scan/node_null_0`. CLI flags override TOML values when both are provided.

### Statistical Model

For orthogroup \(g\), restrict the analysis to carrier species:

\[
S_g = \{i : \text{species } i \text{ has at least one gene-tree tip in } g\}.
\]

For each eligible internal node \(v\), define:

\[
z_{iv} =
\begin{cases}
1 & \text{if species } i \text{ descends from node } v \\
0 & \text{otherwise.}
\end{cases}
\]

The fitted model is the deterministic Bernoulli phylogenetic solver used by the
main pipeline, with node membership as the focal predictor:

\[
y_i \sim \mathrm{Bernoulli}(p_i)
\]

\[
\mathrm{logit}(p_i) = \alpha + \beta_v z_{iv} + C_i\gamma + u_i
\]

\[
u \sim \mathrm{MVN}(0, \sigma^2 P_g).
\]

\(C_i\) contains optional BUSCO/covariate columns from `prep.npz`, and \(P_g\)
is the phylogenetic covariance restricted to \(S_g\). The implementation uses
the same ridge/PQL Bernoulli path with a Firth guard for separation-prone binary
fits. The default focal penalty is intentionally small:
`--focal-ridge-lambda 1e-4`.

For each node:

\[
Z_v = \frac{\hat{\beta}_v}{SE(\hat{\beta}_v)}
\]

and the orthogroup-level scan statistic is:

\[
T_g = \max_{v \in V_g} |Z_v|.
\]

The reported `p_scan` is a max-statistic empirical p-value:

\[
p_{scan} = \frac{1 + \sum_b I(T_g^{(b)} \ge T_g)}{B + 1}.
\]

The null keeps the phenotype, covariates, species covariance, and tested tree
fixed, then row-shuffles the node-membership matrix within clade blocks derived
from the species tree. This breaks node-phenotype association while preserving
the phenotype's blocky phylogenetic geometry.

### Node Gates

Default filters remove uninformative or solver-hostile nodes before fitting:

- `--min-clade-size 3`
- `--min-out-size 10`
- `--min-total-positives 2`

Perfect separation is allowed. Rare traits can genuinely align with a single
node, so the implementation relies on the penalized Bernoulli/Firth-guarded
solver rather than rejecting those nodes.

### Candidate Screening and Calibration

Large gene trees can contain many nearly redundant internal nodes. The default
fast path applies the same candidate-selection rule to observed and null scans:

```bash
pixi run orthoglmm-tools node-scan ... \
  --node-screen-backend jax-ridge \
  --node-screen-topk 64 \
  --workers 8 \
  --worker-threads 1
```

The pipeline is:

1. Apply the hard node gates.
2. Optionally apply a cheap raw split-score prefilter with
   `--node-prefilter-topk` or `--node-prefilter-min-abs-score`.
3. Run a batched JAX logistic-ridge screen and keep the top
   `--node-screen-topk` nodes.
4. Drop near-duplicate masks at or above `--node-prune-similarity`
   (default `0.95`), keeping the stronger raw split.
5. Fit the full deterministic Bernoulli solver on the surviving nodes.

Because the same selection rule is replayed inside each null permutation, the
max-statistic p-value is calibrated to the searched candidate set. Use
`--node-screen-backend none` when you want to fit every eligible node after the
hard gates.

Performance notes:

- Use `--worker-threads 1` for multi-process runs to avoid CPU/JAX thread
  oversubscription.
- Use `--node-screen-pad-nodes` to stabilize the JAX screen's node dimension
  across orthogroups.
- Use `--pad-length` to stabilize the solver species dimension and reduce JAX
  recompilation; the full species count is the safest value when memory allows.

### Outputs

For `--out-prefix results/node_scan`, the command writes:

| File | Contents |
|---|---|
| `results/node_scan.node_scan_summary.csv` | One row per OG: status, carrier count, eligible/tested node counts, `t_obs`, `p_scan`, BH `q_scan_bh`, best node summary, null depth |
| `results/node_scan.node_scan_nodes.csv` | One row per tested node: node size, positives inside/outside, beta, SE, Z, Wald p, odds ratio, solver diagnostics, descendant species |
| `results/node_scan.node_scan_steps.csv` | Accepted/rejected stepwise convergence origins after conditioning on prior accepted nodes |
| `results/node_scan.node_scan_meta.json` | Configuration and provenance |

Prefer `p_scan`/`q_scan_bh` for scan-level interpretation. Treat per-node
`wald_p` as a diagnostic for the selected node, not as the family-wise
orthogroup result.

### Sharded Primary Nulls

For large trees, use the observed/nulls/apply workflow. It runs the observed
scan once, then fits null-only shards that do not repeat observed node models in
every shard:

```bash
# Observed scan only. Keep candidate-screening options identical to the null
# shards except for --node-null-perms.
pixi run orthoglmm-tools node-scan \
  --prep-npz prep.npz \
  --gene-tree-list top_trees.txt \
  --species-tree SpeciesTree.tre \
  --out-prefix results/node_observed \
  --node-null-perms 0 \
  --node-prefilter-topk 128 \
  --node-screen-topk 8 \
  --node-screen-pad-nodes 128 \
  --workers 8 \
  --worker-threads 1 \
  --no-run-stepwise

# Run this command once per shard, changing --node-null-shard-index.
pixi run orthoglmm-tools node-scan \
  --node-null-task fit-nulls \
  --prep-npz prep.npz \
  --gene-tree-list top_trees.txt \
  --species-tree SpeciesTree.tre \
  --out-prefix results/node_null_0 \
  --node-null-shard-index 0 \
  --node-null-n-shards 20 \
  --node-null-perms 200 \
  --node-prefilter-topk 128 \
  --node-screen-topk 8 \
  --node-screen-pad-nodes 128 \
  --workers 8 \
  --worker-threads 1 \
  --no-run-stepwise

pixi run orthoglmm-tools node-scan \
  --node-null-task apply \
  --observed-summary results/node_observed.node_scan_summary.csv \
  --node-null-input 'results/node_null_*.node_scan_nulls.csv' \
  --out-prefix results/node_scan_applied
```

`fit-nulls` uses the same fixed-trait clade row-shuffle null as the full scan,
but it only writes `.node_scan_nulls.csv` and metadata. The final `apply` step
combines those null rows with the observed `t_obs` values and recomputes
`p_scan`, `q_scan_bh`, `null_perms`, and `min_p_resolution`.

Candidate-screening options are part of the hypothesis test. Keep
`--node-prefilter-*`, `--node-screen-*`, node gates, species/covariate inputs,
and `--seed` identical between the observed and null-only shard commands. The
only intended differences are `--node-null-task`, `--node-null-shard-index`,
and the observed command's `--node-null-perms 0`.

The fast profile above is appropriate for exploratory bacteria-scale follow-up.
For a more exhaustive primary scan, increase `--node-screen-topk`, increase or
disable `--node-prefilter-topk`, or use `--node-screen-backend none`; expect a
substantial runtime increase because every retained node is fitted by the full
solver in every null permutation.

The older `fit/apply` path remains available and writes observed rows from each
fit shard:

```bash
pixi run orthoglmm-tools node-scan \
  --node-null-task fit \
  --prep-npz prep.npz \
  --gene-tree-list shard_trees.txt \
  --species-tree SpeciesTree.tre \
  --out-prefix results/node_null_0 \
  --node-null-shard-index 0 \
  --node-null-n-shards 20 \
  --workers 8 \
  --worker-threads 1 \
  --no-run-stepwise
```

The sharded paths currently apply to the primary single-node scan. Stepwise
secondary scans remain available in `--node-null-task full`; sharding secondary
scans needs additional coordination because each step is conditional on the
accepted primary node.

## Stepwise Convergence Scan

Stepwise convergence scanning is enabled by default after the primary scan.
It is intentionally greedy rather than combinatorial.

1. Run the primary max-statistic scan.
2. If `p_scan <= --stepwise-alpha`, lock the best node as a fixed covariate.
3. Scan remaining nodes that are disjoint from locked nodes.
4. Calibrate the secondary max statistic against null scans with the locked
   node held fixed.
5. Stop when the next scan-adjusted p-value exceeds `--stepwise-alpha` or when
   `--max-origins` is reached.

Defaults:

- `--stepwise-alpha 0.05`
- `--max-origins 3`

This does not invent artificial combinations. It only tests internal nodes that
exist in the orthogroup gene tree, and later origins must be disjoint from
previously accepted origins.

## Sequence Triage

Run sequence triage after the main content scan when you want a small,
supplemental handoff list for external sequence-evolution models:

```bash
pixi run sequence-triage \
  --prep-npz prep.npz \
  --gene-tree-glob 'Gene_Trees/*_tree.txt' \
  --species-tree SpeciesTree.tre \
  --orthogroup-sequences-dir Orthogroup_Sequences \
  --count-matrix Orthogroups.GeneCount.tsv \
  --out-csv results/sequence_triage_audit.csv \
  --targets-csv results/sequence_triage_targets.csv
```

The command is pure Python/SciPy/Pandas/DendroPy. It does not import JAX or run
the GLMM solver.

For reproducibility, use a checked-in TOML config file for real runs:

```bash
pixi run sequence-triage --write-config-template sequence_followup.toml
pixi run sequence-triage --config sequence_followup.toml --dry-run
pixi run sequence-triage --config sequence_followup.toml
```

Minimal TOML example:

```toml
[inputs]
prep_npz = "runs/trait/prep.npz"
orthofinder_results = "Results_May11"
species_tree = "inputs/species_tree.nwk"
count_matrix = "inputs/gene_counts.tsv"

[outputs]
outdir = "sequence_followup"

[orthology]
strict_single_copy = false
relaxed_max_copy = 2
relaxed_max_multicopy_species = 2
disable_count_copy_prefilter = true
```

When `orthofinder_results` is provided, the CLI discovers standard
`Resolved_Gene_Trees`/`Gene_Trees` and `Orthogroup_Sequences` paths. When
`outdir` is provided, it writes the standard audit, target, and stem-clade CSVs
inside that directory. CLI flags override TOML values when both are provided.

### Three-Gate Funnel

Gate 1: orthology.

Gene-tree tips are collapsed to species-level gene counts. The default mode is
near-single-copy: it permits a small number of species with two collapsed gene
copies, which catches useful candidates in datasets where alternate
transcripts, unresolved alleles, or minor annotation artifacts are represented
as duplicate tips. By default:

- `--relaxed-max-copy 2`
- `--relaxed-max-multicopy-species 2`
- the raw count matrix is used for metadata, not as a hard copy-number prefilter

Strict mode is available with `--strict-single-copy`. It requires:

\[
\max_i(\text{copy}_{ig}) \le 1
\]

and:

\[
\text{prevalence}_g =
\frac{\#\{i : \text{copy}_{ig} > 0\}}{\#\text{species}} \ge
\texttt{--min-prevalence}.
\]

The default minimum prevalence is `0.80`. This keeps sequence targets close to
single-copy orthology while allowing modest missingness and minor annotation
noise.

Gate 2: alignment safety.

For amino-acid sequence lengths \(L_{ig}\):

\[
\frac{sd(L_g)}{\mathrm{median}(L_g)} < \texttt{--length-sd-frac}.
\]

The default threshold is `0.15`. This removes obvious truncation/fusion cases
that can produce misleading downstream selection tests.

Gate 3: relative evolutionary rate.

The terminal branch assay computes:

\[
RER^{terminal}_{ig} =
\frac{BL^{gene}_{ig}}{BL^{species}_{i} + \epsilon}.
\]

The path assay computes:

\[
RER^{path}_{ig} =
\frac{Path^{gene}_{ig}}{Path^{species}_{i} + \epsilon}.
\]

The default epsilon is `1e-6`. The path assay is useful when a shared internal
or stem branch carries the rate shift and terminal branches alone are flat.

For each assay, trait-positive and trait-negative carrier species are compared
with a one-sided Mann-Whitney U test:

\[
H_A: RER_{positive} > RER_{negative}.
\]

BH FDR is applied separately for each assay across OGs that pass Gates 1-2 and
have valid p-values. The final `best_sequence_signal_fdr` is the best valid FDR
across enabled assays, and `sequence_signal_assays` records which assay or
assays crossed the configured threshold.

### Recommendation Labels

| Label | Meaning |
|---|---|
| `PRIME_SEQUENCE_TARGET` | Passes orthology/alignment gates and has best sequence-signal FDR <= `--prime-fdr-alpha` (default `0.05`) |
| `WEAK_SEQUENCE_TARGET` | Passes gates and has best FDR <= `--weak-fdr-alpha` (default `0.10`) |
| `NO_RATE_SIGNAL` | Passes gates but does not meet weak threshold |
| `ALIGNMENT_RISK` | Orthology gate passed, but sequence-length safety failed |
| `INSUFFICIENT_RER_DATA` | Passed earlier gates, but the rate test lacked valid positive/negative groups |
| `ORTHOLOGY_FAIL` | Failed strict or relaxed orthology gate |

The target CSV is sorted by `best_sequence_signal_fdr` and is meant to seed
manual review or external sequence-model runs. The full audit CSV should be
kept for denominators and failure-mode accounting.

### Strict Single-Copy Mode

The default is intentionally rewarding for discovery and validation: it allows
near-single-copy genes while marking rows that needed relaxed orthology. For a
pure 1:1-only funnel, opt into strict mode explicitly:

```bash
pixi run orthoglmm-tools flag-sequence-targets ... \
  --strict-single-copy
```

Strict mode sets `--relaxed-max-copy 1`, disallows multi-copy species, and uses
the raw count matrix as a hard copy-number prefilter when a count matrix is
provided.

The default near-single-copy mode still collapses transcript suffixes before
counting genes. Species with more than one collapsed gene are allowed only up
to the configured count or fraction threshold, and one representative copy per
species is chosen by sequence-length consistency. Relaxed rows are marked with:

- `relaxed_orthology_flag`
- `n_multicopy_species`
- `allowed_multicopy_species`
- `multicopy_species`
- `relaxed_orthology_used` in `diagnostics`

This default behavior is what allows near-single-copy genes such as
*Prestin/SLC26A5* to be prioritized despite a small number of two-copy
annotation cases.

### Internal/Stem RER Diagnostics

Stem clade RER is scanned after Gates 1-2. By default, this is diagnostic only:

```bash
pixi run orthoglmm-tools flag-sequence-targets ... \
  --stem-clades-csv results/sequence_triage_stem_clades.csv
```

To add an empirical stem max-statistic p-value:

```bash
pixi run orthoglmm-tools flag-sequence-targets ... \
  --stem-null-perms 1000 \
  --stem-clades-csv results/sequence_triage_stem_clades.csv
```

The stem statistic is the best enriched internal-clade ratio:

\[
R^{stem}_v =
\frac{BL^{gene}_{v}}{BL^{species}_{MRCA(v)} + \epsilon}.
\]

Candidate stem clades must satisfy:

- `--stem-min-clade-size` (default `2`)
- `--stem-min-out-size` (default `10`)
- `--stem-min-positive-count` (default `2`)
- `--stem-min-positive-fraction` (default `0.80`)

The stem null is an unrestricted label shuffle across carrier species and is
reported as `stem_scan_p_method=label_shuffle`. Treat it as prioritization
evidence only; it is not a phylogeny-preserving final selection test.

### Outputs

| File | Contents |
|---|---|
| `sequence_triage_audit.csv` | Every assessed OG with gate fields, length metrics, terminal/path RER tests, stem diagnostics, FDRs, recommendation, and diagnostics |
| `sequence_triage_targets.csv` | Gate-passing target table sorted by best sequence-signal FDR |
| `sequence_triage_stem_clades.csv` | Optional per-clade stem diagnostics |

Key audit fields:

- `orthology_filter_pass`, `strict_orthology_filter_pass`,
  `relaxed_orthology_filter_pass`
- `length_sd_pass`, `median_aa_length`, `length_sd_fraction`
- `rer_mannwhitney_p`, `rer_fdr`, `median_rer_positive`,
  `median_rer_negative`
- `path_rer_mannwhitney_p`, `path_rer_fdr`,
  `median_path_rer_positive`, `median_path_rer_negative`
- `stem_best_ratio`, `stem_scan_p`, `stem_scan_fdr`
- `sequence_signal_assays`, `best_sequence_signal_fdr`,
  `recommendation`, `diagnostics`

## Supplemental Annotation Workflow

Sequence triage does not require UniProt, but supplemental tables often need
human-readable gene names. A lightweight annotation pass should be kept
separate from the statistical triage:

1. Extract one representative sequence per prime target. Use a median-length
   representative rather than the first arbitrary FASTA record.
2. Run BLASTp/DIAMOND against a documented UniProt/Swiss-Prot snapshot.
3. Save both raw top-N hits and a top-hit table.
4. Label known-gene hits conservatively, and separate exact known genes from
   broad family-level candidates.

For echolocation, a conservative known-gene panel includes
`SLC26A5`, `OTOF`, `PCDH15`, `CDH23`, `TMC1`, `KCNQ4`, and `PJVK/DFNB59`.
Exact matches to this panel can be described as known auditory/echolocation
genes; broader ion-channel, gap-junction, cilia, synaptic, or sensory receptor
families should be described as manual follow-up candidates.

## Confirmatory Echolocation Example

In the mammal echolocation pilot, the content scan recovered biologically
expected genome-content patterns such as olfactory receptor loss and lower-rank
known auditory content candidates (`PCDH15`, `OTOF`, `CDH23`). Sequence triage
then recovered the classic sequence-level control gene:

- `OG0002610` = *Prestin/SLC26A5*
- Recommendation: `PRIME_SEQUENCE_TARGET`
- Assay: `path_rer`
- `best_sequence_signal_fdr = 0.0216909`
- Relaxed orthology case: `max_gene_copy=2`, `n_multicopy_species=2`
- Swiss-Prot top hit: `S26A5_HUMAN`, 77.0% identity, 99.7% query coverage

Genome-wide denominator from that run:

| Metric | Count |
|---|---:|
| OGs assessed | 39,703 |
| Orthology gate pass | 5,828 |
| Orthology + alignment pass/testable | 4,374 |
| `PRIME_SEQUENCE_TARGET` | 256 |
| `WEAK_SEQUENCE_TARGET` | 115 |

Among the 256 prime sequence targets, exact matches to the canonical
echolocation/auditory convergence panel were limited to *Prestin/SLC26A5*.
Additional sensory/neural/cilia/ion-channel rows were recorded as supplemental
manual-review candidates, not as established echolocation genes.

This is the intended interpretation: the core OrthoGLMM content scan provides
the calibrated genome-content result, and the sequence triage layer routes
known sequence-evolution cases into the right downstream tools.
