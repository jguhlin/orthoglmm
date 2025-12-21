#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(optparse)
  library(ape)
  library(phytools)
  library(geiger)
})

capture_warnings <- function(expr) {
  messages <- character()
  result <- withCallingHandlers(
    expr,
    warning = function(w) {
      messages <<- c(messages, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(result = result, warnings = messages)
}

option_list <- list(
  make_option(c("--tree"), type = "character", help = "Species tree (Newick)"),
  make_option(c("--phenotype-csv"), type = "character", help = "Phenotype CSV"),
  make_option(c("--species-column"), type = "character", default = "Species"),
  make_option(c("--trait-column"), type = "character", help = "Trait column name"),
  make_option(c("--out-csv"), type = "character", help = "Output CSV for model fits"),
  make_option(c("--out-json"), type = "character", default = NA)
)

opt <- parse_args(OptionParser(option_list = option_list))
if (is.null(opt$tree) || is.null(opt$`phenotype-csv`) || is.null(opt$`trait-column`) || is.null(opt$`out-csv`)) {
  stop("--tree, --phenotype-csv, --trait-column, and --out-csv are required")
}

raw <- read.csv(opt$`phenotype-csv`, stringsAsFactors = FALSE)
if (!(opt$`species-column` %in% colnames(raw))) {
  stop(sprintf("Missing species column: %s", opt$`species-column`))
}
if (!(opt$`trait-column` %in% colnames(raw))) {
  stop(sprintf("Missing trait column: %s", opt$`trait-column`))
}

phy <- read.tree(opt$tree)
if (is.null(phy$tip.label)) {
  stop("Tree lacks tip labels")
}

raw$species <- raw[[opt$`species-column`]]
raw$trait <- suppressWarnings(as.numeric(raw[[opt$`trait-column`]]))
raw <- raw[!is.na(raw$trait), ]
common <- intersect(raw$species, phy$tip.label)
if (length(common) < 5) {
  stop("Not enough shared species between tree and trait data")
}

raw <- raw[raw$species %in% common, ]
rownames(raw) <- raw$species
raw <- raw[phy$tip.label, , drop = FALSE]
trait <- raw$trait
names(trait) <- raw$species

lambda_val <- NA_real_
K_val <- NA_real_
tryCatch({
  lambda_val <- phylosig(phy, trait, method = "lambda", test = FALSE)
  K_val <- phylosig(phy, trait, method = "K", test = FALSE)
}, error = function(e) {
  lambda_val <<- NA_real_
  K_val <<- NA_real_
})

models <- c("BM", "OU", "EB", "white", "trend", "lambda", "kappa", "delta")
rows <- list()
for (m in models) {
  fit_status <- "ok"
  warn_msgs <- character()
  fit <- NULL
  res <- capture_warnings(tryCatch({
    fitContinuous(phy, trait, model = m)
  }, error = function(e) {
    fit_status <<- paste0("error:", conditionMessage(e))
    NULL
  }))
  if (!is.null(res$result)) {
    fit <- res$result
    warn_msgs <- res$warnings
    if (length(warn_msgs) > 0) {
      fit_status <- paste("warning", warn_msgs[1], sep = ":")
    }
  }

  lnL <- NA_real_
  aic <- NA_real_
  aicc <- NA_real_
  k <- NA_real_
  sig2 <- NA_real_
  alpha <- NA_real_
  if (!is.null(fit)) {
    if (!is.null(fit$opt)) {
      if (!is.null(fit$opt$lnL)) lnL <- fit$opt$lnL
      if (!is.null(fit$opt$aic)) aic <- fit$opt$aic
      if (!is.null(fit$opt$aicc)) aicc <- fit$opt$aicc
      if (!is.null(fit$opt$k)) k <- fit$opt$k
      if (!is.null(fit$opt$sigsq)) sig2 <- fit$opt$sigsq
      if (!is.null(fit$opt$alpha)) alpha <- fit$opt$alpha
    }
  }
  rows[[length(rows) + 1]] <- data.frame(
    model = m,
    logLik = lnL,
    AIC = aic,
    AICc = aicc,
    k = k,
    sigma2 = sig2,
    alpha = alpha,
    status = fit_status,
    stringsAsFactors = FALSE
  )
}

out <- do.call(rbind, rows)
write.csv(out, opt$`out-csv`, row.names = FALSE)

summary <- list(
  n_species = length(trait),
  lambda = lambda_val,
  blomberg_k = K_val
)

out_json <- opt$`out-json`
if (is.na(out_json) || out_json == "") {
  out_json <- paste0(opt$`out-csv`, ".summary.json")
}
if (requireNamespace("jsonlite", quietly = TRUE)) {
  jsonlite::write_json(summary, out_json, pretty = TRUE, auto_unbox = TRUE)
} else {
  con <- file(out_json, open = "w")
  cat("{\n", file = con)
  cat(sprintf("  \"n_species\": %d,\n", summary$n_species), file = con)
  cat(sprintf("  \"lambda\": %s,\n", ifelse(is.na(summary$lambda), "null", format(summary$lambda, digits = 6))), file = con)
  cat(sprintf("  \"blomberg_k\": %s\n", ifelse(is.na(summary$blomberg_k), "null", format(summary$blomberg_k, digits = 6))), file = con)
  cat("}\n", file = con)
  close(con)
}
cat(sprintf("Wrote %s and %s\n", opt$`out-csv`, out_json))
