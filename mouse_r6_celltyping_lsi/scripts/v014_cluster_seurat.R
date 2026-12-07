# v014: Fig. 2a,b of Wang et al. 2026 (Nat Methods 23:2015, Spatial-ATAC-Hi-C) for mouse brain R6, in-tissue pixels.
# Methods ("Embedding and clustering"): Seurat v5 on the raw GAS (ATAC) / GAD (Hi-C) count matrices:
#   FindVariableFeatures -> ScaleData -> RunPCA -> FindNeighbors -> FindClusters (Louvain) [+ RunUMAP for display].
#   NormalizeData (LogNormalize, Seurat default) is applied before FindVariableFeatures; the paper does not name it.
#   The paper reports 7 GAS clusters (A0-A6) and 8 GAD clusters (H0-H7); its resolution is not given, so the
#   Louvain resolution is scanned (0.05..2.00) and the smallest one giving exactly that many clusters is used.
#   For display only, pixels with < 2,000 fragments take the majority label of their 6 nearest pixels (paper).
# Also: concordance of the two clusterings (contingency table, adjusted Rand index) and the paper's Fig. 2g marker
# genes per cluster. Labels are numbered by Seurat, so A0..A6 / H0..H7 need not match the paper's numbering.
# Usage: Rscript v014_cluster_seurat.R <matrices dir (from v014_gene_matrices.py)> <out dir>
# figures are PDF: Insomnia's R has neither cairo nor X11 (no png device)
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(ggplot2); library(patchwork); library(mclust)})
args <- commandArgs(TRUE); M <- args[1]; O <- args[2]; dir.create(O, showWarnings = FALSE, recursive = TRUE)
set.seed(42)
qc <- read.delim(file.path(M, 'pixel_qc.tsv'), row.names = 1)
MARKERS <- c('Adora2a', 'Penk', 'Satb2', 'Rbfox3', 'Olig2', 'Gbx2')          # Fig. 2g

run <- function(mod, target, prefix) {
  X <- ReadMtx(mtx = file.path(M, mod, 'matrix.mtx.gz'), cells = file.path(M, mod, 'barcodes.tsv'),
               features = file.path(M, mod, 'genes.tsv'), feature.column = 1, cell.column = 1)
  s <- CreateSeuratObject(X, assay = 'RNA')
  s <- NormalizeData(s, verbose = FALSE); s <- FindVariableFeatures(s, verbose = FALSE)
  s <- ScaleData(s, verbose = FALSE); s <- RunPCA(s, npcs = 30, verbose = FALSE)
  s <- FindNeighbors(s, dims = 1:30, verbose = FALSE)
  scan <- data.frame(); chosen <- NA
  for (r in seq(0.05, 2, by = 0.05)) {
    s <- FindClusters(s, resolution = r, algorithm = 1, random.seed = 42, verbose = FALSE)
    k <- length(levels(Idents(s))); scan <- rbind(scan, data.frame(modality = mod, resolution = r, n_clusters = k))
    if (is.na(chosen) && k == target) chosen <- r
  }
  if (is.na(chosen)) chosen <- scan$resolution[which.min(abs(scan$n_clusters - target))]
  s <- FindClusters(s, resolution = chosen, algorithm = 1, random.seed = 42, verbose = FALSE)
  s <- RunUMAP(s, dims = 1:30, verbose = FALSE, seed.use = 42)
  cl <- paste0(prefix, as.character(Idents(s))); names(cl) <- colnames(s)
  um <- Embeddings(s, 'umap'); colnames(um) <- paste0(prefix, '_UMAP', 1:2)
  mk <- intersect(MARKERS, rownames(s))
  avg <- if (length(mk)) do.call(rbind, lapply(split(colnames(s), cl), function(b) rowMeans(GetAssayData(s, layer = 'data')[mk, b, drop = FALSE]))) else NULL
  list(cl = cl, umap = um, scan = scan, res = chosen, k = length(unique(cl)), avg = avg)
}

g <- run('gas', 7, 'A'); h <- run('gad', 8, 'H')
px <- qc[qc$in_tissue == 1, ]
px$GAS_cluster <- g$cl[rownames(px)]; px$GAD_cluster <- h$cl[rownames(px)]
px <- cbind(px, g$umap[match(rownames(px), rownames(g$umap)), ], h$umap[match(rownames(px), rownames(h$umap)), ])
smooth <- function(lab, nfrag) {                                          # display rule: < 2,000 fragments
  xy <- as.matrix(px[, c('array_row', 'array_col')]); out <- lab
  for (i in which(nfrag < 2000 | is.na(lab))) {
    d <- sqrt(colSums((t(xy) - xy[i, ])^2)); d[i] <- Inf
    nb <- order(d)[1:6]; tab <- table(lab[nb]); if (length(tab)) out[i] <- names(tab)[which.max(tab)]
  }
  out
}
px$GAS_cluster_display <- smooth(px$GAS_cluster, px$atac_n_fragment)
px$GAD_cluster_display <- smooth(px$GAD_cluster, px$hic_n_fragment)
write.table(cbind(barcode = rownames(px), px), file.path(O, 'v014_r6_pixel_clusters.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)
write.table(rbind(g$scan, h$scan), file.path(O, 'v014_r6_resolution_scan.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)

both <- !is.na(px$GAS_cluster) & !is.na(px$GAD_cluster)
ari <- adjustedRandIndex(px$GAS_cluster[both], px$GAD_cluster[both])
tab <- table(GAS = px$GAS_cluster[both], GAD = px$GAD_cluster[both])
sink(file.path(O, 'v014_r6_cluster_concordance.txt'))
cat(sprintf('in-tissue pixels %d; with both clusterings %d\n', nrow(px), sum(both)))
cat(sprintf('GAS: %d clusters at resolution %.2f (paper: 7)\nGAD: %d clusters at resolution %.2f (paper: 8)\n', g$k, g$res, h$k, h$res))
cat(sprintf('adjusted Rand index GAS vs GAD = %.3f\n\ncontingency (rows GAS, columns GAD):\n', ari)); print(tab)
cat('\nmean log-normalised GAS of Fig. 2g markers per GAS cluster:\n'); if (is.null(g$avg)) cat('none of the markers among the genes\n') else print(round(g$avg, 3))
cat('\nmean log-normalised GAD of Fig. 2g markers per GAD cluster:\n'); if (is.null(h$avg)) cat('none of the markers among the genes\n') else print(round(h$avg, 3))
sink()

sp_plot <- function(col, title) ggplot(px, aes(array_col, -array_row, colour = .data[[col]])) + geom_point(size = 1.1, shape = 15) +
  coord_equal() + theme_void() + labs(title = title, colour = NULL) + theme(plot.title = element_text(size = 10))
um_plot <- function(x, y, col) ggplot(px, aes(.data[[x]], .data[[y]], colour = .data[[col]])) + geom_point(size = 0.5) +
  theme_classic(base_size = 8) + labs(x = 'UMAP1', y = 'UMAP2', colour = NULL)
p <- (sp_plot('GAD_cluster_display', sprintf('a  Hi-C (GAD), %d clusters', h$k)) | um_plot('H_UMAP1', 'H_UMAP2', 'GAD_cluster')) /
     (sp_plot('GAS_cluster_display', sprintf('b  ATAC (GAS), %d clusters', g$k)) | um_plot('A_UMAP1', 'A_UMAP2', 'GAS_cluster')) +
     plot_annotation(title = sprintf('Mouse brain R6, Spatial-ATAC-Hi-C: pixel clusters (ARI GAS vs GAD = %.2f)', ari))
ggsave(file.path(O, 'v014_r6_clusters.pdf'), p, width = 9, height = 8)
cat(readLines(file.path(O, 'v014_r6_cluster_concordance.txt')), sep = '\n')
