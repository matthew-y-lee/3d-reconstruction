# Export 3D structures to .vtk with FLAMINGO's own tFlamingorLite::write.vtk (for ParaView).
# - backbone (300 kb) of one cell at FLAMINGO iterations 1,25,...,150 and final
# - final Tensor-FLAMINGO 30 kb structure of the same cell (this run) and the published one
# The lookup table is the genomic bin index, so colouring by it shows the chromosome path.
# Usage: Rscript export_vtk.R <trace dir> <results dir> <published dir> <out dir> <cell>
suppressMessages(library(tFlamingorLite))
a <- commandArgs(TRUE); trace <- a[1]; res_dir <- a[2]; pub_dir <- a[3]; out <- a[4]; cell <- as.integer(a[5])
dir.create(out, showWarnings = FALSE, recursive = TRUE)
P <- read.table(gzfile(file.path(trace, paste0('P_Cell_', cell, '.tsv.gz'))), header = TRUE)
IF <- as.matrix(read.table(file.path(dirname(trace), '..', 'pipeline3', 'low_res_contact_maps_FLAMINGO', paste0('IF_Cell_', cell, '.txt.gz'))))
keep <- which(apply(IF, 1, function(r) any(!is.na(r))))      # bins FLAMINGO keeps
keep <- keep[keep >= 48]   # q-arm only (0-based bin 47 = 14.1 Mb); the isolated p-arm bins 32-37 sit far away and dominate the frame
last <- max(P$iter)
# rigid (Kabsch) rotation of each iteration onto the final backbone so frames share an orientation;
# distances, and so the structure itself, are unchanged
ref <- as.matrix(P[P$iter == last & P$bin %in% keep, c('x','y','z')]); ref_c <- colMeans(ref)
align <- function(X) {
  Xc <- sweep(X, 2, colMeans(X)); R0 <- sweep(ref, 2, ref_c)
  sv <- svd(t(Xc) %*% R0); D <- diag(c(1, 1, sign(det(sv$u %*% t(sv$v)))))
  sweep(Xc %*% sv$u %*% D %*% t(sv$v), 2, ref_c, '+')
}
for (t in unique(c(1, 25, 50, 75, 100, 125, 150, last))) {
  t <- min(t, last); s <- P[P$iter == t & P$bin %in% keep, ]
  tag <- if (t == last) sprintf('final_iter%03d', t) else sprintf('iter%03d', t)
  write.vtk(points = align(as.matrix(s[, c('x','y','z')])), lookup_table = s$bin, name = paste('chr21 300kb backbone', tag),
            opt_path = file.path(out, sprintf('Cell%d_backbone_%s.vtk', cell, tag)))
}
r <- read.table(file.path(res_dir, paste0('Cell_', cell, '.txt')), header = TRUE)
write.vtk(points = r[, 2:4], lookup_table = r[, 1], name = 'chr21 30kb Tensor-FLAMINGO (this run)',
          opt_path = file.path(out, sprintf('Cell%d_30kb_final_this_run.vtk', cell)))
p <- read.table(file.path(pub_dir, paste0('FLAMINGO_Cell_', cell, '.txt')))
write.vtk(points = p[, 2:4], lookup_table = p[, 1], name = 'chr21 30kb Tensor-FLAMINGO (published)',
          opt_path = file.path(out, sprintf('Cell%d_30kb_published.vtk', cell)))
print(dir(out))
