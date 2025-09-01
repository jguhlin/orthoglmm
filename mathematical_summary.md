# Mathematical Summary of the Phylogenetic Generalized Linear Mixed Model

This document outlines the mathematical and statistical methodology used in the `orthoglmm` pipeline. The approach is a fully Bayesian Phylogenetic Generalized Linear Mixed Model (PGLMM).

## 1. Overview

The goal is to identify orthogroups (gene families) whose presence, absence, or copy number is associated with a given phenotype across a set of species, while accounting for the non-independence of species due to their shared evolutionary history.

The core of the analysis is a Bayesian mixed model where the phenotype is modeled as a function of fixed effects (including the orthogroup) and a random effect that captures the phylogenetic signal.

## 2. The Phylogenetic Covariance Matrix (V)

The phylogenetic relatedness between species is encoded in a covariance matrix **V**, which is derived from the species tree under a Brownian motion model of trait evolution.

1.  A patristic distance matrix **D** is calculated from the species tree, where each entry *D<sub>ij</sub>* is the sum of branch lengths connecting species *i* and *j*.
2.  The distance matrix is converted to a covariance matrix: **V = max(D) - D**.
3.  This matrix is then standardized to a correlation matrix, which we also call **V** for simplicity, by scaling it so that all diagonal elements are 1.
4.  For computational efficiency, the Cholesky decomposition of this matrix is calculated: **V = LL<sup>T</sup>**. The factor **L** is used in the model.

## 3. The Bayesian Mixed Model

The model is specified in a hierarchical Bayesian framework. The exact formulation depends on the type of the phenotype data.

### 3.1. For Continuous (Gaussian) Phenotypes

The model for a continuous trait **Y** is:

$$ 
\mathbf{y} = \mathbf{X\beta} + \mathbf{u} + \mathbf{e} 
$$

Where:
- **y**: An *n* x 1 vector of continuous phenotype values for *n* species, centered by subtracting the mean.
- **X**: An *n* x *p* design matrix of *p* fixed effects, including an intercept and other covariates. When testing an orthogroup, its standardized value is included as a column in **X**.
- **β**: A *p* x 1 vector of coefficients for the fixed effects.
- **u**: An *n* x 1 vector of random effects representing the phylogenetic signal. It is modeled as:
  $$ 
  \mathbf{u} \sim \mathcal{N}(0, \sigma_g^2 \mathbf{V}) 
  $$
  This is implemented efficiently as **u** = σ<sub>g</sub>**Lε**, where **ε** ~ N(0, **I**).
- **e**: An *n* x 1 vector of residual errors, modeled as:
  $$ 
  \mathbf{e} \sim \mathcal{N}(0, \sigma_e^2 \mathbf{I}) 
  $$

### 3.2. For Binary (Logistic) Phenotypes

For a binary trait, we model the log-odds (logit) of the outcome:

$$ 
\eta = \mathbf{X\beta} + \mathbf{u} 
$$
$$ 
P(y_i = 1) = \text{logit}^{-1}(\eta_i) 
$$

The residual variance is fixed (at π²/3 on the latent scale), so there is no **e** term to estimate.

### 3.3. Priors

The model is Bayesian, so all parameters are given prior distributions:
- **β** (fixed effects): $\beta_j \sim \mathcal{N}(0, 10^2)$ or a regularization prior like the Horseshoe prior.
- **σ<sub>g</sub>** (phylogenetic SD): $\sigma_g \sim \text{HalfCauchy}(1)$
- **σ<sub>e</sub>** (residual SD, Gaussian only): $\sigma_e \sim \text{HalfCauchy}(1)$

## 4. Model Fitting and Inference

The model is fit using modern Bayesian inference methods available in `numpyro`.

- **Stochastic Variational Inference (SVI)**: A fast, approximate method used for the primary screen of all orthogroups. It finds the parameters of a distribution (the "guide") that best approximates the true posterior.
- **No-U-Turn Sampler (NUTS)**: A highly efficient Markov Chain Monte Carlo (MCMC) algorithm used to draw accurate samples from the true posterior distribution. This is suitable for detailed analysis of high-priority candidates.

## 5. Hypothesis Testing

Instead of p-values, we use the posterior distribution of the **β** coefficient corresponding to the orthogroup being tested.

An orthogroup is considered to have a significant association with the phenotype if the **95% credible interval** of its **β** coefficient does not include zero. A positive **β** implies a positive association, and a negative **β** implies a negative association.
