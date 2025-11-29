#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(optparse)
  library(ape)
  library(MCMCglmm)
  library(coda)
})

option_list <- list(
  make_option("--input-csv", type = "character"),
  make_option("--tree", type = "character"),
  make_option("--species-column", type = "character", default = "species"),
  make_option("--trait-column", type = "character", default = "trait"),
  make_option("--presence-column", type = "character", default = "gene_presence"),
  make_option("--copy-column", type = "character", default = "copy_number"),
  make_option("--replicate-column", type = "character", default = "replicate_id"),
  make_option("--mode", type = "character", default = "presence"),
  make_option("--nitt", type = "integer", default = 13000),
  make_option("--burnin", type = "integer", default = 3000),
  make_option("--thin", type = "integer", default = 10),
  make_option("--output-csv", type = "character"),
  make_option("--rep-start", type = "integer", default = NA),
  make_option("--rep-end", type = "integer", default = NA)
)
opt <- parse_args(OptionParser(option_list = option_list))
required <- c("input-csv", "tree", "output-csv")
for (name in required) {
  if (is.null(opt[[name]])) stop(paste0("--", name, " is required"))
}

raw <- read.csv(opt$`input-csv`, stringsAsFactors = FALSE)
phy <- read.tree(opt$tree)
phy <- compute.brlen(phy)
if (!is.rooted(phy)) {
  phy <- root(phy, outgroup = phy$tip.label[1], resolve.root = TRUE)
}
phy$edge.length[phy$edge.length <= 0] <- 1e-6
if (is.null(phy$node.label)) {
  phy$node.label <- paste0("node", seq_len(phy$Nnode))
} else {
  phy$node.label <- make.unique(ifelse(phy$node.label == "" | is.na(phy$node.label), "node", phy$node.label))
}
mode <- match.arg(opt$mode, c("presence", "copy"))
rep_ids <- sort(unique(raw[[opt$`replicate-column`]]))
if (!is.na(opt$`rep-start`)) {
  rep_ids <- rep_ids[rep_ids >= opt$`rep-start`]
}
if (!is.na(opt$`rep-end`)) {
  rep_ids <- rep_ids[rep_ids <= opt$`rep-end`]
}
results <- list()

inv_phy <- inverseA(phy, nodes = "TIPS", scale = FALSE)$Ainv

for (rep_id in rep_ids) {
  sub <- raw[raw[[opt$`replicate-column`]] == rep_id, ]
  response_col <- if (mode == "presence") opt$`presence-column` else opt$`copy-column`
  sub <- sub[!is.na(sub[[response_col]]) & !is.na(sub[[opt$`trait-column`]]), ]
  common <- intersect(sub[[opt$`species-column`]], phy$tip.label)
  status <- "ok"
  beta <- se <- eff_size <- pMCMC <- NA_real_
  ess <- NA_real_
  if (length(common) < 5) {
    status <- "not_enough_species"
  } else {
    sub <- sub[sub[[opt$`species-column`]] %in% common, ]
    rownames(sub) <- sub[[opt$`species-column`]]
    sub <- sub[phy$tip.label, , drop = FALSE]
    df <- data.frame(
      response = sub[[response_col]],
      trait_value = sub[[opt$`trait-column`]],
      animal = phy$tip.label
    )
    family <- if (mode == "presence") "categorical" else "poisson"
    prior <- list(G = list(G1 = list(V = 1, nu = 0.002)), R = list(V = 1, nu = 0.002))
    tryCatch({
      fit <- MCMCglmm(
        response ~ trait_value,
        random = ~ animal,
        pedigree = NULL,
        family = family,
        data = df,
        ginverse = list(animal = inv_phy),
        prior = prior,
        nitt = opt$nitt,
        burnin = opt$burnin,
        thin = opt$thin,
        verbose = FALSE
      )
      post <- fit$Sol[, "trait_value"]
      beta <- mean(post)
      se <- sd(post)
      eff_size <- posterior.mode(post)
      pMCMC <- 2 * min(mean(post > 0), mean(post < 0))
      ess <- effectiveSize(post)
    }, error = function(e) {
      status <<- paste0("error:", conditionMessage(e))
    })
  }
  results[[length(results) + 1]] <- data.frame(
    replicate_id = rep_id,
    mode = mode,
    beta = beta,
    se = se,
    eff_size = eff_size,
    pMCMC = pMCMC,
    ess = ess,
    status = status,
    stringsAsFactors = FALSE
  )
}

write.csv(do.call(rbind, results), opt$`output-csv`, row.names = FALSE)
