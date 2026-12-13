# v003: full 30 kb Tensor-FLAMINGO structures (K562 chr21) with backbones from network-predicted tensors.
#
# Tensor-FLAMINGO (tflamingo.main_func) = 300 kb backbone from the low-res map + 30 kb intra-domain
# structures (one per 300 kb domain) from the high-res map + assembly of the domains onto the backbone
# (assembly uses the high-res map too). The networks predict only the 300 kb tensor, so every variant
# here uses the ADMM high-res tensor for the domains and the assembly, and differs only in the backbone:
#   admm_full         ADMM low-res tensor (pipeline3/low_res_contact_maps_FLAMINGO), unmasked
#   admm_masked       ADMM low-res tensor with the networks' coverage mask (|i-j| < 96 bins), matched control
#   nn_raw_dna_pop    network from raw input (+DNA, +pooled input), out-of-fold      (v002)
#   nn_x10_conv5_pop  network from ADMM iterate X_10 (+conv, +pooled input), out-of-fold (v002)
# Per cell, the intra-domain structures are computed once (saved as RDS) and shared by all variants, so
# the variants differ only by their backbone; each backbone uses set.seed(cell) (same omega subsample
# rule as the v002 backbones). Same FLAMINGO parameters as FLAMINGO_reconstruct.R: sample_rate 0.75,
# lambda 10, max_dist 0.01, max_iter 500.
# Writes <ext>/v003_tflamingo_30kb/<tag>/Cell_<k>.txt (frag_id x y z) and <tag>/backbone_Cell_<k>.rds;
# resumable (skips finished files).
# Usage: Rscript v003_tflamingo_30kb.R <cell> [nThread] [tags comma-separated]
suppressMessages(library(tFlamingorLite))
a <- commandArgs(TRUE)
idx <- as.integer(a[1]); nT <- if (length(a) > 1) as.integer(a[2]) else 6
EXT <- Sys.getenv('TFL_EXT', 'data')
O <- file.path(EXT, 'v003_tflamingo_30kb')
V2 <- file.path(EXT, 'v002_nn_flamingo')
LOW <- c(admm_full = file.path(EXT, 'pipeline3/low_res_contact_maps_FLAMINGO'),
         admm_masked = file.path(V2, 'admm_masked/low_res_contact_maps_FLAMINGO'),
         nn_raw_dna_pop = file.path(V2, 'nn_raw_dna_pop/low_res_contact_maps_FLAMINGO'),
         nn_x10_conv5_pop = file.path(V2, 'nn_x10_conv5_pop/low_res_contact_maps_FLAMINGO'))
tags <- if (length(a) > 2) strsplit(a[3], ',')[[1]] else names(LOW)
HIGH <- file.path(EXT, 'pipeline3/high_res_contact_maps_FLAMINGO')
f <- function(d, k) file.path(d, paste0(k, '_Cell_', idx, '.txt.gz'))
load_obj <- function(d) tFlamingorLite:::tflamingo.load_data(f(d, 'PD'), f(d, 'IF'), 'chr21')

dir.create(O, showWarnings = FALSE)
todo <- tags[!file.exists(file.path(O, tags, paste0('Cell_', idx, '.txt')))]
if (length(todo) == 0) { cat('cell', idx, 'all done\n'); quit(save = 'no') }
t0 <- Sys.time()
high <- load_obj(HIGH)
intra_f <- file.path(O, 'intra_domain', paste0('Cell_', idx, '.rds'))
if (file.exists(intra_f)) {
  intra <- readRDS(intra_f)
} else {
  tmp <- file.path(O, 'temp', paste0('Cell', idx))
  unlink(tmp, recursive = TRUE); dir.create(tmp, recursive = TRUE)
  flamingo.divide_domain(tmp, high, 300000, 30000)
  set.seed(idx)
  intra <- flamingo.reconstruct_structure(tmp, 0.75, 10, 0.01, nT)
  dir.create(dirname(intra_f), showWarnings = FALSE)
  saveRDS(intra, paste0(intra_f, '.tmp')); file.rename(paste0(intra_f, '.tmp'), intra_f)
  setwd(O); unlink(tmp, recursive = TRUE)
  cat('cell', idx, 'intra-domain done,', length(intra), 'domains,', format(Sys.time() - t0), '\n')
}
for (tag in todo) {
  t1 <- Sys.time()
  dir.create(file.path(O, tag), showWarnings = FALSE)
  set.seed(idx)
  bb <- flamingo.reconstruct_backbone_structure(load_obj(LOW[[tag]]), 0.75, 10, 0.01, nT)
  saveRDS(bb, file.path(O, tag, paste0('backbone_Cell_', idx, '.rds')))
  res <- flamingo.assemble_structure(bb, high, intra, 500)
  out <- file.path(O, tag, paste0('Cell_', idx, '.txt'))
  write.table(res, paste0(out, '.tmp'), sep = '\t', col.names = TRUE, row.names = FALSE)
  file.rename(paste0(out, '.tmp'), out)
  cat('cell', idx, tag, 'done in', format(Sys.time() - t1), nrow(res), 'beads\n')
}
