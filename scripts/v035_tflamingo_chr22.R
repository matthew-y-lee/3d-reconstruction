# v035: full 30 kb Tensor-FLAMINGO structures for K562 test chr22, network (v009 full model, K*=10) vs ADMM-150.
# One 300 kb backbone per cell (from the 300 kb ADMM tensor, v035_lowres_admm.py), set.seed(cell), shared by both
# tags; per tag the intra-domain structures and the assembly use that tag's 30 kb tensor, each with set.seed(cell),
# so the two structures differ only through the 30 kb map. FLAMINGO parameters as FLAMINGO_reconstruct.R
# (sample_rate 0.75, lambda 10, max_dist 0.01, max_iter 500). Inputs: v035_write_flamingo_inputs.py in
# <V>/maps/{low,high_admm,high_net}. Writes <V>/{admm,net}/Cell_<k>.txt (frag_id x y z), <V>/backbone/Cell_<k>.rds.
# Seed control: env V035_SEED (default = cell) seeds the intra-domain solve and V035_SUFFIX is appended to the output
# folder (e.g. V035_SEED=1009 V035_SUFFIX=_seed2 gives <V>/admm_seed2), with the same backbone.
# Usage: Rscript v035_tflamingo_chr22.R <cell> [nThread] [tags]
suppressMessages(library(tFlamingorLite))
a <- commandArgs(TRUE)
idx <- as.integer(a[1]); nT <- if (length(a) > 1) as.integer(a[2]) else 4
tags <- if (length(a) > 2) strsplit(a[3], ',')[[1]] else c('admm', 'net')
SEED <- as.integer(Sys.getenv("V035_SEED", idx)); SUF <- Sys.getenv("V035_SUFFIX", "")
V <- file.path(Sys.getenv('TFL_EXT', 'data'), 'v035_k562_3d')
TMP <- Sys.getenv('V035_TMP', file.path(V, 'temp'))
f <- function(d, k) file.path(V, 'maps', d, paste0(k, '_Cell_', idx, '.txt.gz'))
load_obj <- function(d) tFlamingorLite:::tflamingo.load_data(f(d, 'PD'), f(d, 'IF'), 'chr22')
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
