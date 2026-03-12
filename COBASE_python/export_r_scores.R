# Export R score_env lists to CSV files that Python can read
library(utils)

rdata_path <- "D:/Docs/UNI/Y3/Y3Q3/BFP_AM/Copula-Forecasting/COBASE_github/Results/Scores/score_env_Mock_data_mout_10.RData"
out_dir    <- "D:/Docs/UNI/Y3/Y3Q3/BFP_AM/Copula-Forecasting/COBASE_python/r_exported"

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

env <- new.env()
load(rdata_path, envir = env)

cat("Objects in score_env:\n")
cat(ls(env), sep = "\n")
cat("\n")

# Export each score list as a CSV: rows = time steps, columns = methods
for (list_name in c("es_list", "vs0_list", "vs0w_list", "vs1_list", "vs1w_list")) {
  if (exists(list_name, envir = env)) {
    score_list <- get(list_name, envir = env)
    cat(sprintf("Exporting %s with %d methods\n", list_name, length(score_list)))

    # Each element is a vector of length nout
    df <- as.data.frame(score_list, check.names = FALSE)
    write.csv(df, file.path(out_dir, paste0(list_name, ".csv")), row.names = FALSE)
  } else {
    cat(sprintf("  %s not found\n", list_name))
  }
}

# Export crps_list separately (each element is a matrix nout x d)
if (exists("crps_list", envir = env)) {
  crps_list <- get("crps_list", envir = env)
  cat(sprintf("Exporting crps_list with %d methods\n", length(crps_list)))

  # Save mean CRPS per method (average over dimensions)
  crps_means <- sapply(crps_list, function(x) {
    if (is.matrix(x)) rowMeans(x) else x
  })
  df <- as.data.frame(crps_means, check.names = FALSE)
  write.csv(df, file.path(out_dir, "crps_list_mean.csv"), row.names = FALSE)

  # Also save the full crps per method as individual CSVs would be too many,
  # so save method names and dimensions
  cat(sprintf("  crps dimensions: %d x %d\n", nrow(crps_list[[1]]),
              ifelse(is.matrix(crps_list[[1]]), ncol(crps_list[[1]]), 1)))
}

# Export mvpp_list method names
if (exists("mvpp_list", envir = env)) {
  mvpp_list <- get("mvpp_list", envir = env)
  cat(sprintf("mvpp_list methods: %s\n", paste(names(mvpp_list), collapse = ", ")))
}

# Export timing_list
if (exists("timing_list", envir = env)) {
  timing_list <- get("timing_list", envir = env)
  df <- data.frame(method = names(timing_list), time = unlist(timing_list))
  write.csv(df, file.path(out_dir, "timing_list.csv"), row.names = FALSE)
}

# Export obs and ensfc for comparison
if (exists("obs", envir = env)) {
  obs <- get("obs", envir = env)
  write.csv(as.data.frame(obs), file.path(out_dir, "obs.csv"), row.names = FALSE)
}

cat("\nDone. Files saved to:", out_dir, "\n")
