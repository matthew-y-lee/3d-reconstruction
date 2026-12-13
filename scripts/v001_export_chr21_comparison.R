# v001: chr21-only comparison of this run's Tensor-FLAMINGO structure with the published one
# (predictions/30kb/K562_snHi-C). For one cell:
#  - keep only the 30 kb chr21 beads present in both structures (same fragment ids)
#  - centre each and scale it to unit RMS radius (FLAMINGO coordinates have arbitrary scale)
#  - rotate ours onto the published one (Kabsch, proper rotation only; shape unchanged)
#  - write both with FLAMINGO's tFlamingorLite::write.vtk, lookup table = fragment id
#  - write the aligned coordinates + RMSD for plotting
# Usage: Rscript scripts/v001_export_chr21_comparison.R <ours dir> <published dir> <out prefix> <cell>
suppressMessages(library(tFlamingorLite))
a <- commandArgs(TRUE); ours_dir <- a[1]; pub_dir <- a[2]; pre <- a[3]; cell <- as.integer(a[4])
o <- read.table(file.path(ours_dir, paste0('Cell_', cell, '.txt')), header = TRUE)
p <- read.table(file.path(pub_dir, paste0('FLAMINGO_Cell_', cell, '.txt')))
colnames(o) <- colnames(p) <- c('frag', 'x', 'y', 'z')
ids <- intersect(o$frag, p$frag)
O <- as.matrix(o[match(ids, o$frag), 2:4]); P <- as.matrix(p[match(ids, p$frag), 2:4])
norm1 <- function(X) { X <- sweep(X, 2, colMeans(X)); X / sqrt(mean(rowSums(X^2))) }
O <- norm1(O); P <- norm1(P)
sv <- svd(t(O) %*% P); D <- diag(c(1, 1, sign(det(sv$u %*% t(sv$v)))))
O_al <- O %*% sv$u %*% D %*% t(sv$v)
rmsd <- sqrt(mean(rowSums((O_al - P)^2)))
# mirror image check: chirality is not identifiable from contacts, so also report the reflected fit
sv2 <- svd(t(O %*% diag(c(1, 1, -1))) %*% P); D2 <- diag(c(1, 1, sign(det(sv2$u %*% t(sv2$v)))))
rmsd_mirror <- sqrt(mean(rowSums(((O %*% diag(c(1, 1, -1))) %*% sv2$u %*% D2 %*% t(sv2$v) - P)^2)))
write.vtk(points = O_al, lookup_table = ids, name = paste('chr21 30kb this run, Cell', cell),
          opt_path = paste0(pre, '_Cell', cell, '_this_run.vtk'))
write.vtk(points = P, lookup_table = ids, name = paste('chr21 30kb published, Cell', cell),
          opt_path = paste0(pre, '_Cell', cell, '_published.vtk'))
write.table(data.frame(frag = ids, O_al, P), paste0(pre, '_Cell', cell, '_aligned_coords.tsv'),
            sep = '\t', row.names = FALSE, quote = FALSE,
            col.names = c('frag', 'x_ours', 'y_ours', 'z_ours', 'x_pub', 'y_pub', 'z_pub'))
cat(sprintf('Cell %d: ours %d beads, published %d, shared %d (frag %d-%d); RMSD after rotation %.3f (mirror %.3f), in units of RMS radius\n',
            cell, nrow(o), nrow(p), length(ids), min(ids), max(ids), rmsd, rmsd_mirror))
