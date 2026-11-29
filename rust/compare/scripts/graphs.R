library("ggplot2")

# Resolve paths relative to this script (compare/scripts/graphs.R), so it runs
# from anywhere without the TECNICO environment variable.
args <- commandArgs(trailingOnly = FALSE)
fileArg <- sub("^--file=", "", args[grep("^--file=", args)])
scriptDir <- if (length(fileArg) > 0) dirname(normalizePath(fileArg)) else getwd()
dataDirEnv <- Sys.getenv("DATA_DIR", unset = "")
plotsDirEnv <- Sys.getenv("PLOTS_DIR", unset = "")
dataDir <- if (!nzchar(dataDirEnv)) normalizePath(file.path(scriptDir, "..", "data")) else normalizePath(dataDirEnv)
plotsDir <- if (!nzchar(plotsDirEnv)) file.path(scriptDir, "..", "plots") else plotsDirEnv
dir.create(plotsDir, showWarnings = FALSE, recursive = TRUE)

# The project's four deliverables. "mpi" is pure MPI scaled by process count;
# "hybrid" is MPI+OpenMP with threads on (see benchmark-config.json).
programs <- c("serial", "omp", "mpi", "hybrid")

readProgram <- function(name) {
  d <- read.csv(file.path(dataDir, sprintf("comparison.%s.csv", name)),
                header = TRUE, strip.white = TRUE)
  d$program <- name
  d
}

df <- do.call(rbind, lapply(programs, readProgram))
df$program <- factor(df$program, ordered = TRUE, levels = programs)

# Put every variant on the same x axis: CORES USED, not the raw column.
#
# numberOfThreads means threads for serial/omp and processes for mpi/hybrid, and the
# hybrid spends several cores per process. Plotting it raw would place a hybrid run at
# half (or less) of the resources it actually used, so it would appear to beat the other
# variants by exactly the factor it was given. The thread count comes from the manifest
# the benchmark writes beside the data, read without a JSON package so the script keeps
# its two dependencies.
hybridThreads <- 1
cfgPath <- file.path(dataDir, "benchmark-config.json")
if (file.exists(cfgPath)) {
  m <- regmatches(readLines(cfgPath, warn = FALSE),
                  regexpr('"hybridThreadsPerRank"[[:space:]]*:[[:space:]]*[0-9]+',
                          readLines(cfgPath, warn = FALSE)))
  m <- m[nzchar(m)]
  if (length(m) > 0) hybridThreads <- as.integer(sub('.*:[[:space:]]*', '', m[1]))
}
df$cores <- ifelse(df$program == "hybrid", df$numberOfThreads * hybridThreads,
                   df$numberOfThreads)

# Keep just the instance name ("../instances/NAME.in" -> "NAME").
df$fileName <- sub("\\.in$", "", basename(as.character(df$fileName)))

# Total wall-clock time from the recorded phases.
df$total <- df$readInput + df$initialLR + df$loop + df$finalFiltering

# Speedup = serial total / this run's total, per instance.
df$speedup <- NA_real_
for (inst in unique(df$fileName)) {
  serialTotal <- df$total[df$program == "serial" & df$fileName == inst]
  df$speedup[df$fileName == inst] <- serialTotal / df$total[df$fileName == inst]
}
df$speedup[df$speedup == 0] <- NaN

savePlot <- function(p, file) {
  ggsave(file.path(plotsDir, file), p, width = 11, height = 4, dpi = 120)
}

xlab <- sprintf("Cores used (hybrid: processes x %d threads)", hybridThreads)

savePlot(
  ggplot(df, aes(cores, total, color = program, group = program, fill = program)) +
    geom_bar(stat = "identity", position = position_dodge()) +
    labs(x = xlab, y = "Time (s)", title = "Total execution time") +
    facet_grid(. ~ fileName),
  "time.bar.png")

savePlot(
  ggplot(df, aes(cores, total, color = program, group = program)) +
    geom_line() + geom_point() +
    labs(x = xlab, y = "Time (s)", title = "Total execution time") +
    facet_grid(. ~ fileName),
  "time.line.png")

savePlot(
  ggplot(df, aes(cores, speedup, color = program, group = program, fill = program)) +
    geom_bar(stat = "identity", position = position_dodge()) +
    labs(x = xlab, y = "Speedup", title = "Speedup vs serial") +
    facet_grid(. ~ fileName),
  "speedup.bar.png")

savePlot(
  ggplot(df, aes(cores, speedup, color = program, group = program)) +
    geom_line() + geom_point() +
    geom_hline(yintercept = 1, linetype = "dashed", color = "grey50") +
    labs(x = xlab, y = "Speedup", title = "Speedup vs serial") +
    facet_grid(. ~ fileName),
  "speedup.line.png")

cat("Wrote plots to", normalizePath(plotsDir), "\n")

# Optional LaTeX summary tables for the report (only if those packages exist).
tablePkgs <- c("dplyr", "reshape2", "knitr", "kableExtra")
if (all(vapply(tablePkgs, requireNamespace, logical(1), quietly = TRUE))) {
  suppressMessages({
    library(dplyr); library(reshape2); library(knitr); library(kableExtra)
  })
  print(kable(dcast(df, fileName ~ program + numberOfThreads, value.var = "total"),
              format = "latex", caption = "Total execution time", booktabs = TRUE))
  print(kable(dcast(df, fileName ~ program + numberOfThreads, value.var = "speedup"),
              format = "latex", caption = "Speedup", booktabs = TRUE))
} else {
  cat("(Skipping LaTeX tables: install", paste(tablePkgs, collapse = ", "), "to enable.)\n")
}
