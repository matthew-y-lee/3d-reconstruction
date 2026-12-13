# v038: Tensor-FLAMINGO structures (300 kb backbone + 30 kb intra-domain, assembled) for one Takei window of one R6
# tensor, every slice, from the inputs of v038_flamingo_window_inputs.py. FLAMINGO parameters as FLAMINGO_reconstruct.R
# and v035 (sample_rate 0.75, lambda 10, max_dist 0.01, assembly max_iter 500); set.seed(slice) for the backbone and
# the intra-domain solve. Writes <dir>/struct/Cell_<k>.txt (frag_id x y z, 30 kb beads of the aligned window).
# Usage: Rscript v038_flamingo_window.R <window dir> [nThread] [first slice] [last slice]
suppressMessages(library(tFlamingorLite))
a <- commandArgs(TRUE)
D <- normalizePath(a[1]); nT <- if (length(a) > 1) as.integer(a[2]) else 4
J <- jsonlite::fromJSON(file.path(D, 'window.json'))
k0 <- if (length(a) > 2) as.integer(a[3]) else 1; k1 <- if (length(a) > 3) as.integer(a[4]) else J$slices
f <- function(d, k, t) file.path(D, d, paste0(t, '_Cell_', k, '.txt.gz'))
load_obj <- function(d, k) tFlamingorLite:::tflamingo.load_data(f(d, k, 'PD'), f(d, k, 'IF'), J$chrom)
dir.create(file.path(D, 'struct'), showWarnings = FALSE)
for (k in k0:k1) {
  out <- file.path(D, 'struct', paste0('Cell_', k, '.txt'))
  if (file.exists(out)) next
  t0 <- Sys.time()
  set.seed(k)
  bb <- flamingo.reconstruct_backbone_structure(load_obj('low', k), 0.75, 10, 0.01, nT)
  tmp <- file.path(D, paste0('tmp_', k)); unlink(tmp, recursive = TRUE); dir.create(tmp)
  high <- load_obj('high', k)
  flamingo.divide_domain(tmp, high, 300000, 30000)
  set.seed(k)
  intra <- flamingo.reconstruct_structure(tmp, 0.75, 10, 0.01, nT)
  setwd(D); unlink(tmp, recursive = TRUE)
  res <- flamingo.assemble_structure(bb, high, intra, 500)
  write.table(res, paste0(out, '.tmp'), sep = '\t', col.names = TRUE, row.names = FALSE)
  file.rename(paste0(out, '.tmp'), out)
  cat(J$chrom, 'slice', k, nrow(res), 'beads,', length(intra), 'domains,', format(Sys.time() - t0), '\n')
}
