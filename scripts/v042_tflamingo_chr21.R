# v042: 30 kb Tensor-FLAMINGO structures of K562 chr21 for the STORM validation, from three 30 kb tensors:
# net4 (v009 4-chromosome network, train chr17/18/19/21), netfull (v009 full network, train chr1-19 + chr21), admm
# (pipeline ADMM-150 tensor), netval21 (v012 CV fold with chr21 held out, train chr18-20). Same procedure as v035_tflamingo_chr22.R: one 300 kb backbone per cell (pipeline
# low_res_contact_maps_FLAMINGO, set.seed(cell)) shared by all tags; per tag the intra-domain solve and assembly use
# that tag's 30 kb map with set.seed(cell). FLAMINGO parameters as FLAMINGO_reconstruct.R (0.75, 10, 0.01, 500).
# 30 kb inputs: v035_write_flamingo_inputs.py into <V>/maps/high_<tag>. Writes <V>/<tag><suffix>/Cell_<k>.txt.
# Seed control: V035_SEED / V035_SUFFIX as in v035. Usage: Rscript v042_tflamingo_chr21.R <cell> [nThread] [tags]
suppressMessages(library(tFlamingorLite))
a <- commandArgs(TRUE)
idx <- as.integer(a[1]); nT <- if (length(a) > 1) as.integer(a[2]) else 4
tags <- if (length(a) > 2) strsplit(a[3], ',')[[1]] else c('admm', 'net4', 'netfull', 'netval21')
SEED <- as.integer(Sys.getenv("V035_SEED", idx)); SUF <- Sys.getenv("V035_SUFFIX", "")
V <- file.path(Sys.getenv('TFL_EXT', 'data'), 'v042_storm_chr21')
LOW <- file.path(Sys.getenv('TFL_EXT', 'data'), 'pipeline3/low_res_contact_maps_FLAMINGO')
TMP <- Sys.getenv('V035_TMP', file.path(V, 'temp'))
f <- function(d, k) if (d == 'low') file.path(LOW, paste0(k, '_Cell_', idx, '.txt.gz')) else
  file.path(V, 'maps', d, paste0(k, '_Cell_', idx, '.txt.gz'))
load_obj <- function(d) tFlamingorLite:::tflamingo.load_data(f(d, 'PD'), f(d, 'IF'), 'chr21')
todo <- tags[!file.exists(file.path(V, paste0(tags, SUF), paste0('Cell_', idx, '.txt')))]
if (length(todo) == 0) { cat('cell', idx, 'all done\n'); quit(save = 'no') }
bb_f <- file.path(V, 'backbone', paste0('Cell_', idx, '.rds'))
if (file.exists(bb_f)) bb <- readRDS(bb_f) else {
  t0 <- Sys.time(); set.seed(idx)
  bb <- flamingo.reconstruct_backbone_structure(load_obj('low'), 0.75, 10, 0.01, nT)
  dir.create(dirname(bb_f), showWarnings = FALSE); saveRDS(bb, bb_f)
  cat('cell', idx, 'backbone', nrow(bb), 'beads,', format(Sys.time() - t0), '\n')
}
for (tag in todo) {
  t1 <- Sys.time()
  high <- load_obj(paste0('high_', tag))
  tmp <- file.path(TMP, paste0(tag, '_Cell', idx))
  unlink(tmp, recursive = TRUE); dir.create(tmp, recursive = TRUE)
  flamingo.divide_domain(tmp, high, 300000, 30000)
  set.seed(SEED)
  intra <- flamingo.reconstruct_structure(tmp, 0.75, 10, 0.01, nT)
  setwd(V); unlink(tmp, recursive = TRUE)
  cat('cell', idx, tag, 'intra-domain', length(intra), 'domains,', format(Sys.time() - t1), '\n')
  res <- flamingo.assemble_structure(bb, high, intra, 500)
  dir.create(file.path(V, paste0(tag, SUF)), showWarnings = FALSE)
  out <- file.path(V, paste0(tag, SUF), paste0('Cell_', idx, '.txt'))
  write.table(res, paste0(out, '.tmp'), sep = '\t', col.names = TRUE, row.names = FALSE)
  file.rename(paste0(out, '.tmp'), out)
  cat('cell', idx, tag, 'done in', format(Sys.time() - t1), nrow(res), 'beads\n')
}
