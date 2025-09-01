# PhD-Level Novelty: Potential Research Directions

This document outlines potential extensions to the `orthoglmm` project to introduce additional layers of methodological novelty for a PhD-level contribution.

### 1. Incorporate Gene Tree Evolution (High Priority) **[Completed]**

- **Concept:** The current model uses orthogroup copy number or presence/absence as a predictor. This simplifies the evolutionary history of the gene family. A more sophisticated approach would be to use metrics derived from the orthogroup's own gene tree.
- **Implementation:**
    - Perform gene tree-species tree reconciliation to infer duplication and loss events.
    - Extract features from the reconciled tree to use as predictors in the mixed model. Examples:
        - Branch-specific rates of gene duplication/loss.
        - Total number of duplications or losses within specific clades.
        - A measure of discordance between the gene tree and the species tree.
- **Novelty:** This moves the research question from "Is the gene present?" to "**How** is the gene family evolving, and is that pattern linked to the phenotype?" This is a more direct test of an evolutionary hypothesis.

### 2. Account for Phylogenetic Uncertainty

- **Concept:** The analysis currently relies on a single, fixed species tree, but this tree is only an estimate. A more robust analysis would account for this uncertainty.
- **Implementation:**
    - Obtain a posterior distribution of species trees (e.g., from a Bayesian phylogenetics program like BEAST or MrBayes).
    - Run the `orthoglmm` analysis across a sample (e.g., 100) of these trees.
    - Average the results (e.g., the `β` coefficients and credible intervals) across the tree distribution.
- **Novelty:** This adds a significant layer of robustness to any conclusions. A finding that is consistent across the range of plausible species trees is much stronger than one based on a single, potentially incorrect, topology.

### 3. Model Clade-Specific Effects (Phylogenetic Random Slopes)

- **Concept:** The current model assumes that a gene's effect (`β`) is constant across the entire phylogeny. This may not be true; a gene's functional importance could differ between major clades (e.g., mammals vs. insects).
- **Implementation:**
    - Modify the Bayesian model to allow the `β` coefficient for the orthogroup to vary across the tree. This is known as a "random slopes" model.
    - The model would estimate both the mean effect of the gene and the variance of its effect across the phylogeny.
- **Novelty:** This allows for testing the hypothesis of evolutionary heterogeneity in a gene's function. It asks not just "Is there an association?" but "Has the nature of that association evolved?"