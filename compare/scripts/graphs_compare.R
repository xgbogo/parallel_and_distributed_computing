
library("ggplot2")

args <- commandArgs(trailingOnly = FALSE)
fileArg <- sub("^--file=", "", args[grep("^--file=", args)])
scriptDir <- if (length(fileArg) > 0) dirname(normalizePath(fileArg)) else getwd()
pairedEnv <- Sys.getenv("PAIRED_CSV", unset = "")
plotsEnv <- Sys.getenv("PLOTS_DIR", unset = "")
pairedPath <- if (!nzchar(pairedEnv)) file.path(scriptDir, "..", "data", "paired.csv") else pairedEnv
plotsDir <- if (!nzchar(plotsEnv)) file.path(scriptDir, "..", "plots") else plotsEnv
dir.create(plotsDir, showWarnings = FALSE, recursive = TRUE)

df <- read.csv(pairedPath, header = TRUE, strip.white = TRUE)
df$fileName <- sub("\\.in$", "", basename(as.character(df$fileName)))
df$program <- factor(df$program, levels = c("serial", "omp", "mpi", "hybrid"))

long <- rbind(
  data.frame(fileName = df$fileName, program = df$program, cores = df$cores, language = "c++", seconds = df$cppSeconds),
  data.frame(fileName = df$fileName, program = df$program, cores = df$cores, language = "rust", seconds = df$rustSeconds)
)

savePlot <- function(p, file) {
  ggsave(file.path(plotsDir, file), p, width = 11, height = 4, dpi = 120)
}

df$speedup <- df$cppSeconds / df$rustSeconds
df$speedup[!is.finite(df$speedup)] <- NaN

savePlot(
  ggplot(long, aes(cores, seconds, fill = language, group = language)) +
    geom_bar(stat = "identity", position = position_dodge()) +
    labs(x = "Cores used", y = "Time (s)", title = "C++ and Rust wall-clock time") +
    facet_grid(program ~ fileName),
  "time.bar.png")

savePlot(
  ggplot(long, aes(cores, seconds, color = language, linetype = program, group = interaction(language, program))) +
    geom_line() + geom_point() +
    labs(x = "Cores used", y = "Time (s)", title = "C++ and Rust wall-clock time") +
    facet_grid(. ~ fileName),
  "time.line.png")

savePlot(
  ggplot(df, aes(cores, speedup, fill = program, group = program)) +
    geom_bar(stat = "identity", position = position_dodge()) +
    labs(x = "Cores used", y = "C++ time / Rust time", title = "Speedup of Rust versus C++") +
    facet_grid(. ~ fileName),
  "speedup.bar.png")

savePlot(
  ggplot(df, aes(cores, speedup, color = program, group = program)) +
    geom_line() + geom_point() +
    geom_hline(yintercept = 1, linetype = "dashed", color = "grey50") +
    labs(x = "Cores used", y = "C++ time / Rust time", title = "Speedup of Rust versus C++") +
    facet_grid(. ~ fileName),
  "speedup.line.png")

cat("Wrote plots to", normalizePath(plotsDir), "\n")
