# v002: export the final FLAMINGO backbone (300 kb) of one cell from the ADMM tensor (masked control) and
# from the two network-predicted tensors, with tFlamingorLite::write.vtk, for ParaView.
# q-arm bins with reads only (0-based bin >= 48; the isolated p-arm bins sit far away, as in v001);
# every structure is centred, scaled to unit RMS radius and Kabsch-rotated (mirror allowed) onto the
# ADMM structure, so the renders share one frame. lookup table = 0-based genomic bin.
# Usage: Rscript v002_export_backbone_vtk.R <cell>
suppressMessages(library(tFlamingorLite))
cell <- as.integer(commandArgs(TRUE)[1])
O <- file.path(Sys.getenv('TFL_EXT', 'data'), 'v002_nn_flamingo')
out <- 'output'
IF <- as.matrix(read.table(file.path(O, 'admm_masked', 'low_res_contact_maps_FLAMINGO', paste0('IF_Cell_', cell, '.txt.gz'))))
valid <- apply(IF, 1, function(r) any(!is.na(r)))   # bins FLAMINGO has data for
keep <- which(valid) - 1; keep <- keep[keep >= 48]
get <- function(tag) {
  P <- read.table(gzfile(file.path(O, tag, 'backbone_trace', paste0('P_Cell_', cell, '.tsv.gz'))), header = TRUE)
  P <- P[P$iter == max(P$iter), ]
  X <- as.matrix(P[match(keep + 1, P$bin), c('x', 'y', 'z')])
  X <- sweep(X, 2, colMeans(X)); X / sqrt(mean(rowSums(X^2)))
}
ref <- get('admm_masked')
align <- function(X) {
  best <- NULL
  for (s in c(1, -1)) {
    Xm <- X %*% diag(c(1, 1, s)); sv <- svd(t(Xm) %*% ref)
    D <- diag(c(1, 1, sign(det(sv$u %*% t(sv$v))))); Y <- Xm %*% sv$u %*% D %*% t(sv$v)
    r <- sqrt(mean(rowSums((Y - ref)^2)))
    if (is.null(best) || r < best$r) best <- list(Y = Y, r = r)
  }
  cat(sprintf('RMSD to ADMM (unit RMS radius): %.3f\n', best$r)); best$Y
}
for (tag in c('admm_masked', 'nn_raw_dna_pop', 'nn_x10_conv5_pop')) {
  Y <- if (tag == 'admm_masked') ref else align(get(tag))
  write.vtk(points = Y, lookup_table = keep, name = paste('chr21 300kb backbone', tag),
            opt_path = file.path(out, sprintf('v002_backbone_Cell%d_%s.vtk', cell, tag)))
}
