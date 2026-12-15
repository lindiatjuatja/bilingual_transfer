#!/usr/bin/env Rscript
# Batch-fit lme4 mixed models, used in scripts/evaluate_transfer/priming/calculate_priming_effect.py.
#
# Usage: Rscript fit_lmer.R <manifest.csv> <output_dir>
#
# manifest.csv columns: id, data_csv, formula, reml ("TRUE"/"FALSE")
#   - data_csv: path to a CSV with the columns `formula` references
#   - formula: an R mixed-model formula, e.g. "y ~ x + (1 | group)"
#
# Writes, under <output_dir>:
#   status.csv  -- id, error, warnings   (one row per job; "" when none)
#   coefs.csv   -- id, term, Estimate, SE, DF, T.stat, P.val
#                  (one row per fixed-effect term, only for jobs that fit)
#   ranef.csv   -- id, grp, Std          (one row per random-effect group,

suppressMessages(library(lmerTest)) # re-exports lme4::lmer w/ Satterthwaite df/p

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: fit_lmer.R <manifest.csv> <output_dir>")
}
manifest_path <- args[1]
output_dir <- args[2]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

manifest <- read.csv(manifest_path, stringsAsFactors = FALSE)

# Fit one job. Returns list(coef_df, ranef_df, error, warnings); coef_df /
# ranef_df are NULL if the fit errored.
fit_one <- function(job) {
  warnings_seen <- character(0)
  coef_df <- NULL
  ranef_df <- NULL
  fit_error <- NA_character_

  tryCatch({
    withCallingHandlers({
      data <- read.csv(job$data_csv)
      model <- lmer(as.formula(job$formula), data = data, REML = isTRUE(as.logical(job$reml)))

      cm <- summary(model)$coefficients
      coef_df <- data.frame(
        term = rownames(cm),
        Estimate = cm[, "Estimate"],
        SE = cm[, "Std. Error"],
        DF = cm[, "df"],
        T.stat = cm[, "t value"],
        P.val = cm[, "Pr(>|t|)"],
        row.names = NULL
      )

      vc <- as.data.frame(VarCorr(model))
      ranef_df <- data.frame(grp = vc$grp, Std = vc$sdcor, row.names = NULL)
    }, warning = function(w) {
      warnings_seen[[length(warnings_seen) + 1]] <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    })
  }, error = function(e) {
    fit_error <<- conditionMessage(e)
  })

  list(coef_df = coef_df, ranef_df = ranef_df, error = fit_error, warnings = warnings_seen)
}

status_rows <- vector("list", nrow(manifest))
coef_rows <- list()
ranef_rows <- list()

for (i in seq_len(nrow(manifest))) {
  job <- manifest[i, ]
  cat(sprintf("[fit_lmer] %s ...\n", job$id))
  r <- fit_one(job)

  status_rows[[i]] <- data.frame(
    id = job$id,
    error = ifelse(is.na(r$error), "", r$error),
    warnings = paste(r$warnings, collapse = " ;; "),
    row.names = NULL
  )
  if (!is.null(r$coef_df)) {
    coef_rows[[length(coef_rows) + 1]] <- cbind(id = job$id, r$coef_df)
  }
  if (!is.null(r$ranef_df)) {
    ranef_rows[[length(ranef_rows) + 1]] <- cbind(id = job$id, r$ranef_df)
  }
}

empty_coefs <- data.frame(
  id = character(), term = character(), Estimate = double(), SE = double(),
  DF = double(), T.stat = double(), P.val = double()
)
empty_ranef <- data.frame(id = character(), grp = character(), Std = double())

write.csv(do.call(rbind, status_rows), file.path(output_dir, "status.csv"), row.names = FALSE)
write.csv(
  if (length(coef_rows)) do.call(rbind, coef_rows) else empty_coefs,
  file.path(output_dir, "coefs.csv"), row.names = FALSE
)
write.csv(
  if (length(ranef_rows)) do.call(rbind, ranef_rows) else empty_ranef,
  file.path(output_dir, "ranef.csv"), row.names = FALSE
)
cat(sprintf(
  "[fit_lmer] done: %d job(s), %d fixed-effect row(s), %d random-effect row(s)\n",
  nrow(manifest), sum(vapply(coef_rows, nrow, integer(1))), sum(vapply(ranef_rows, nrow, integer(1)))
))
