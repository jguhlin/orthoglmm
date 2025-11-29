#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(optparse)
  library(ape)
  library(phylolm)
})

increment_counter <- function(counter, key) {
  if (is.null(counter[[key]])) {
    counter[[key]] <- 1
  } else {
    counter[[key]] <- counter[[key]] + 1
  }
  counter
}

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
  make_option(c("--input-csv"), type = "character", help = "Long-format CSV from simulate_traits.py"),
  make_option(c("--tree"), type = "character", help = "Species tree (Newick)"),
  make_option(c("--species-column"), type = "character", default = "species"),
  make_option(c("--trait-column"), type = "character", default = "trait"),
  make_option(c("--presence-column"), type = "character", default = "gene_presence"),
  make_option(c("--copy-column"), type = "character", default = "copy_number"),
  make_option(c("--replicate-column"), type = "character", default = "replicate_id"),
  make_option(c("--mode"), type = "character", default = "presence", help = "presence or copy"),
  make_option(c("--output-csv"), type = "character", help = "Destination CSV for summary stats"),
  make_option(c("--rep-start"), type = "integer", default = NA),
  make_option(c("--rep-end"), type = "integer", default = NA)
)

opt <- parse_args(OptionParser(option_list = option_list))
if (is.null(opt$`input-csv`) || is.null(opt$tree) || is.null(opt$`output-csv`)) {
  stop("--input-csv, --tree, and --output-csv are required")
}

raw <- read.csv(opt$`input-csv`, stringsAsFactors = FALSE)
phy <- read.tree(opt$tree)
if (is.null(phy$tip.label)) {
  stop("Tree lacks tip labels")
}
mode <- match.arg(opt$mode, choices = c("presence", "copy"))

rep_ids <- sort(unique(raw[[opt$`replicate-column`]]))
if (!is.na(opt$`rep-start`)) {
  rep_ids <- rep_ids[rep_ids >= opt$`rep-start`]
}
if (!is.na(opt$`rep-end`)) {
  rep_ids <- rep_ids[rep_ids <= opt$`rep-end`]
}
results <- list()
status_counts <- list()
fit_counts <- list()

for (rep_id in rep_ids) {
  sub <- raw[raw[[opt$`replicate-column`]] == rep_id, ]
  sub <- sub[!is.na(sub[[opt$`trait-column`]]), ]
  if (mode == "presence") {
    response_col <- opt$`presence-column`
  } else {
    response_col <- opt$`copy-column`
  }
  sub <- sub[!is.na(sub[[response_col]]), ]
  common <- intersect(sub[[opt$`species-column`]], phy$tip.label)
  status <- "ok"
  fit_status <- "not_run"
  design_kappa <- NA_real_
  beta <- se <- stat <- pval <- loglik <- NA_real_
  if (length(common) < 5) {
    status <- "not_enough_species"
  } else {
    sub <- sub[sub[[opt$`species-column`]] %in% common, ]
    rownames(sub) <- sub[[opt$`species-column`]]
    sub <- sub[phy$tip.label, , drop = FALSE]
    df <- data.frame(
      response = sub[[response_col]],
      trait_value = sub[[opt$`trait-column`]],
      species = rownames(sub)
    )
    rownames(df) <- df$species
    if (length(unique(df$response)) < 2) {
      status <- "degenerate_response"
      df <- NULL
    }
    if (!is.null(df) && length(unique(df$trait_value)) < 2) {
      status <- "degenerate_trait"
      df <- NULL
    }
    if (!is.null(df)) {
      design_kappa <- tryCatch(kappa(model.matrix(~ trait_value, data = df)), error = function(e) NA_real_)
      if (!is.na(design_kappa) && is.finite(design_kappa) && design_kappa > 1e8) {
        fit_status <- "ill_conditioned_design"
      } else {
        fit_status <- "ok"
      }
    }
    tryCatch({
      if (!is.null(df) && mode == "presence") {
        warn_fit <- capture_warnings(phyloglm(response ~ trait_value, data = df, phy = phy, boot = 0, method = "logistic_IG10"))
        fit <- warn_fit$result
        if (length(warn_fit$warnings) > 0) {
          if (fit_status == "ok") {
            fit_status <- paste("warning", warn_fit$warnings[1], sep = ":")
          } else {
            fit_status <- paste(fit_status, "| warning:", warn_fit$warnings[1])
          }
        }
        summ <- summary(fit)
        coef_tab <- summ$coefficients
        if (!is.null(coef_tab) && "trait_value" %in% rownames(coef_tab)) {
          beta <- coef_tab["trait_value", "Estimate"]
          if ("StdErr" %in% colnames(coef_tab)) se <- coef_tab["trait_value", "StdErr"]
          if (is.na(se) && "Std. Error" %in% colnames(coef_tab)) se <- coef_tab["trait_value", "Std. Error"]
          if ("z.value" %in% colnames(coef_tab)) stat <- coef_tab["trait_value", "z.value"]
          if (is.na(stat) && "z value" %in% colnames(coef_tab)) stat <- coef_tab["trait_value", "z value"]
          if ("p.value" %in% colnames(coef_tab)) pval <- coef_tab["trait_value", "p.value"]
          if (is.na(pval) && "Pr(>|z|)" %in% colnames(coef_tab)) pval <- coef_tab["trait_value", "Pr(>|z|)"]
          loglik <- as.numeric(logLik(fit))
        } else {
          status <- "missing_coefficients"
        }
      } else if (!is.null(df)) {
        warn_fit <- capture_warnings(phylolm(response ~ trait_value, data = df, phy = phy, model = "lambda"))
        fit <- warn_fit$result
        if (length(warn_fit$warnings) > 0) {
          if (fit_status == "ok") {
            fit_status <- paste("warning", warn_fit$warnings[1], sep = ":")
          } else {
            fit_status <- paste(fit_status, "| warning:", warn_fit$warnings[1])
          }
        }
        summ <- summary(fit)
        coef_tab <- summ$coefficients
        if (!is.null(coef_tab) && "trait_value" %in% rownames(coef_tab)) {
          beta <- coef_tab["trait_value", "Estimate"]
          if ("Std. Error" %in% colnames(coef_tab)) se <- coef_tab["trait_value", "Std. Error"]
          if (!is.na(se) && is.finite(se)) stat <- beta / se
          pval <- 2 * pnorm(-abs(stat))
          loglik <- as.numeric(logLik(fit))
        } else {
          status <- "missing_coefficients"
        }
      }
    }, error = function(e) {
      status <<- paste0("error:", conditionMessage(e))
      fit_status <<- "error"
    })
  }
  status_counts <- increment_counter(status_counts, status)
  fit_counts <- increment_counter(fit_counts, fit_status)
  results[[length(results) + 1]] <- data.frame(
    replicate_id = rep_id,
    mode = mode,
    beta = beta,
    se = se,
    stat = stat,
    p_value = pval,
    logLik = loglik,
    status = status,
    fit_status = fit_status,
    design_kappa = design_kappa,
    stringsAsFactors = FALSE
  )
}

out <- do.call(rbind, results)
write.csv(out, opt$`output-csv`, row.names = FALSE)
cat(sprintf("Status counts for %s (output %s):\n", mode, opt$`output-csv`))
for (nm in names(status_counts)) {
  cat(sprintf("  status=%s -> %d\n", nm, status_counts[[nm]]))
}
cat(sprintf("Fit-status counts for %s:\n", mode))
for (nm in names(fit_counts)) {
  cat(sprintf("  fit_status=%s -> %d\n", nm, fit_counts[[nm]]))
}
