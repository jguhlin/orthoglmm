#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(optparse)
  library(ape)
  library(brms)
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
  make_option("--iter", type = "integer", default = 2000),
  make_option("--warmup", type = "integer", default = 500),
  make_option("--chains", type = "integer", default = 4),
  make_option("--adapt-delta", type = "double", default = 0.99),
  make_option("--max-treedepth", type = "integer", default = 15),
  make_option("--output-csv", type = "character"),
  make_option("--output-rds", type = "character", default = NA),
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
mode <- match.arg(opt$mode, c("presence", "copy"))
rep_ids <- sort(unique(raw[[opt$`replicate-column`]]))
if (!is.na(opt$`rep-start`)) {
  rep_ids <- rep_ids[rep_ids >= opt$`rep-start`]
}
if (!is.na(opt$`rep-end`)) {
  rep_ids <- rep_ids[rep_ids <= opt$`rep-end`]
}
results <- list()

for (rep_id in rep_ids) {
  sub <- raw[raw[[opt$`replicate-column`]] == rep_id, ]
  response_col <- if (mode == "presence") opt$`presence-column` else opt$`copy-column`
  sub <- sub[!is.na(sub[[response_col]]) & !is.na(sub[[opt$`trait-column`]]), ]
  common <- intersect(sub[[opt$`species-column`]], phy$tip.label)
  status <- "ok"
  beta <- se <- rhat <- ess <- NA_real_
  if (length(common) < 5) {
    status <- "not_enough_species"
  } else {
    sub <- sub[sub[[opt$`species-column`]] %in% common, ]
    rownames(sub) <- sub[[opt$`species-column`]]
    sub <- sub[phy$tip.label, , drop = FALSE]
    df <- data.frame(
      response = sub[[response_col]],
      trait_value = sub[[opt$`trait-column`]],
      species = phy$tip.label
    )
    family <- if (mode == "presence") bernoulli() else poisson()
    formula <- bf(response ~ trait_value + (1|gr(species, cov = A)), center = FALSE)
    cov_list <- list(A = ape::vcv(phy, corr = TRUE))
    tryCatch({
      fit <- brm(
        formula,
        data = df,
        data2 = cov_list,
        family = family,
        iter = opt$iter,
        warmup = opt$warmup,
        chains = opt$chains,
        control = list(
          adapt_delta = opt$`adapt-delta`,
          max_treedepth = opt$`max-treedepth`
        ),
        silent = TRUE,
        refresh = 0
      )
      summ <- summary(fit)
      beta <- summ$fixed["trait", "Estimate"]
      se <- summ$fixed["trait", "Est.Error"]
      rhat <- summ$fixed["trait", "Rhat"]
      ess <- summ$fixed["trait", "Bulk_ESS"]
      if (!is.na(opt$`output-rds`)) {
        saveRDS(fit, file = sprintf("%s_rep%s.rds", opt$`output-rds`, rep_id))
      }
    }, error = function(e) {
      status <<- paste0("error:", conditionMessage(e))
    })
  }
  results[[length(results) + 1]] <- data.frame(
    replicate_id = rep_id,
    mode = mode,
    beta = beta,
    se = se,
    rhat = rhat,
    ess = ess,
    status = status,
    stringsAsFactors = FALSE
  )
}

write.csv(do.call(rbind, results), opt$`output-csv`, row.names = FALSE)
