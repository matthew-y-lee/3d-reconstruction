# v017: Fig. 2a,b clustering of mouse brain R6 following the Methods of Wang et al. 2026 (Nat Methods 23:2015)
# word for word, with Seurat 5.1.0 (the paper's version; library from v017_env_seurat51.sh):
#   "we first identified highly variable features from the GAS matrix/GAD score matrix using the FindVariableFeatures
#    function. Linear transformation (scaling) was then applied to these variable features and PCA was performed on the
#    scaled data. We then constructed a kNN graph using the FindNeighbors function and applied the Louvain algorithm via
#    the FindClusters function ... For visualization, pixels with fewer than 2,000 fragments were assigned the majority
#    cluster label ... of their six nearest neighboring pixels based on Euclidean distance."
# Normalisation: the Methods name none, but in Seurat 5.1.0 ScaleData stops without a 'data' layer ("Please run
# NormalizeData and retry"), so the paper's run must have normalised; the default NormalizeData (LogNormalize, 1e4) is
# used ('paper'). For comparison, 'rawcounts' scales the raw counts themselves (counts copied into the data layer).
# Differences from v014: Seurat's default arguments everywhere the paper gives none (vst 2,000 features, 50 PCs, FindNeighbors dims 1:10, Louvain =
# algorithm 1), Seurat 5.1.0 instead of 6.0.1. The paper's resolution is not given: the resolution giving its 7 (GAS) /
# 8 (GAD) clusters is found by scan (0.05..2.00); the cluster count at Seurat's default 0.8 is also reported.
# Scores: 4-neighbour spatial coherence (vs shuffled labels) and ARI against the v015 projected cell types.
# Usage: Rscript v017_cluster_paper.R <v014 matrices dir> <v015 pixel_celltypes tsv> <out dir>
# figures are PDF: Insomnia's R has neither cairo nor X11
lib51 <- Sys.getenv('LIB51'); if (nzchar(lib51)) .libPaths(c(lib51, .libPaths()))
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(ggplot2); library(patchwork); library(mclust)})
args <- commandArgs(TRUE); M <- args[1]; PT <- args[2]; O <- args[3]; dir.create(O, showWarnings = FALSE, recursive = TRUE)
set.seed(42)
cat('Seurat', as.character(packageVersion('Seurat')), 'SeuratObject', as.character(packageVersion('SeuratObject')), '\n')
qc <- read.delim(file.path(M, 'pixel_qc.tsv'), row.names = 1)
pt <- read.delim(PT); rownames(pt) <- pt$barcode
MARKERS <- c('Adora2a', 'Penk', 'Satb2', 'Rbfox3', 'Olig2', 'Gbx2', 'Cldn11')   # Fig. 2g / Extended Data Fig. 5h

coherence <- function(lab, xy) {
  key <- paste(xy[, 1], xy[, 2]); idx <- setNames(seq_along(key), key); same <- c()
  for (d in list(c(0, 1), c(1, 0))) { j <- idx[paste(xy[, 1] + d[1], xy[, 2] + d[2])]; ok <- !is.na(j); same <- c(same, lab[ok] == lab[j[ok]]) }
  mean(same)
}

run <- function(mod, target, prefix, lognorm) {
  X <- ReadMtx(mtx = file.path(M, mod, 'matrix.mtx.gz'), cells = file.path(M, mod, 'barcodes.tsv'),
               features = file.path(M, mod, 'genes.tsv'), feature.column = 1, cell.column = 1)
  X <- X[, colnames(X) %in% rownames(qc)[qc$in_tissue == 1]]
  s <- CreateSeuratObject(X)
  if (lognorm) s <- NormalizeData(s, verbose = FALSE) else LayerData(s, layer = 'data') <- LayerData(s, layer = 'counts')
  s <- FindVariableFeatures(s, verbose = FALSE)
  s <- ScaleData(s, verbose = FALSE)
  s <- RunPCA(s, verbose = FALSE)
  s <- FindNeighbors(s, verbose = FALSE)
  s <- FindClusters(s, verbose = FALSE, random.seed = 42); k_default <- length(levels(Idents(s)))
  scan <- data.frame(); chosen <- NA
  for (r in seq(0.05, 2, by = 0.05)) {
    s <- FindClusters(s, resolution = r, random.seed = 42, verbose = FALSE)
    k <- length(levels(Idents(s))); scan <- rbind(scan, data.frame(modality = mod, lognorm = lognorm, resolution = r, n_clusters = k))
    if (is.na(chosen) && k == target) chosen <- r
  }
  if (is.na(chosen)) chosen <- scan$resolution[which.min(abs(scan$n_clusters - target))]
  s <- FindClusters(s, resolution = chosen, random.seed = 42, verbose = FALSE)
  s <- RunUMAP(s, dims = 1:10, verbose = FALSE, seed.use = 42)
  cl <- paste0(prefix, as.character(Idents(s))); names(cl) <- colnames(s)
  um <- Embeddings(s, 'umap'); colnames(um) <- paste0(prefix, '_UMAP', 1:2)
  depth <- log10(colSums(X)); E <- Embeddings(s, 'pca')[, 1:10]
  rho <- max(abs(apply(E, 2, function(z) cor(z, depth, method = 'spearman'))))
  mk <- intersect(MARKERS, rownames(s))
  lay <- 'data'
  avg <- if (length(mk)) do.call(rbind, lapply(split(colnames(s), cl), function(b) rowMeans(LayerData(s, layer = lay)[mk, b, drop = FALSE]))) else NULL
  list(cl = cl, umap = um, scan = scan, res = chosen, k = length(unique(cl)), k_default = k_default, rho = rho, avg = avg,
       nvar = length(VariableFeatures(s)), npc = ncol(Embeddings(s, 'pca')))
}

px <- qc[qc$in_tissue == 1, ]; xy <- as.matrix(px[, c('array_row', 'array_col')])
smooth <- function(lab, nfrag) {                                           # display rule of the Methods
  out <- lab
  for (i in which(nfrag < 2000 | is.na(lab))) {
    d <- sqrt(colSums((t(xy) - xy[i, ])^2)); d[i] <- Inf
    nb <- order(d)[1:6]; tab <- table(lab[nb]); if (length(tab)) out[i] <- names(tab)[which.max(tab)]
  }
  out
}
summ <- data.frame(); scans <- list(); fits <- list()
for (ln in c(TRUE, FALSE)) {
  g <- run('gas', 7, 'A', ln); h <- run('gad', 8, 'H', ln); tag <- if (ln) 'paper' else 'rawcounts'
  fits[[tag]] <- list(g = g, h = h); scans[[tag]] <- rbind(g$scan, h$scan)
  for (f in list(g, h)) {
    lab <- f$cl[rownames(px)]; ok <- !is.na(lab)
    y <- pt[rownames(px), 'major']; okp <- ok & !is.na(y)
    summ <- rbind(summ, data.frame(run = tag, modality = if (identical(f, g)) 'GAS' else 'GAD', n_var_features = f$nvar, n_pcs = f$npc,
      resolution = f$res, n_clusters = f$k, n_clusters_res0.8 = f$k_default,
      coherence = round(coherence(lab[ok], xy[ok, ]), 3), chance = round(mean(replicate(20, coherence(sample(lab[ok]), xy[ok, ]))), 3),
      ARI_vs_projection = round(adjustedRandIndex(lab[okp], y[okp]), 3), max_abs_rho_depth_PC1_10 = round(f$rho, 2)))
  }
}
p0 <- fits$paper
px$GAS_cluster <- p0$g$cl[rownames(px)]; px$GAD_cluster <- p0$h$cl[rownames(px)]
px <- cbind(px, p0$g$umap[match(rownames(px), rownames(p0$g$umap)), ], p0$h$umap[match(rownames(px), rownames(p0$h$umap)), ])
px$GAS_cluster_display <- smooth(px$GAS_cluster, px$atac_n_fragment)
px$GAD_cluster_display <- smooth(px$GAD_cluster, px$hic_n_fragment)
px$GAS_cluster_rawcounts <- fits$rawcounts$g$cl[rownames(px)]; px$GAD_cluster_rawcounts <- fits$rawcounts$h$cl[rownames(px)]
write.table(cbind(barcode = rownames(px), px), file.path(O, 'v017_r6_pixel_clusters.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)
write.table(do.call(rbind, scans), file.path(O, 'v017_r6_resolution_scan.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)
write.table(summ, file.path(O, 'v017_r6_cluster_summary.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)

both <- !is.na(px$GAS_cluster) & !is.na(px$GAD_cluster)
sink(file.path(O, 'v017_r6_cluster_report.txt'))
cat('Seurat', as.character(packageVersion('Seurat')), '\n\n'); print(summ, row.names = FALSE)
cat(sprintf('\npaper run: ARI GAS vs GAD = %.3f\ncontingency (rows GAS, columns GAD):\n', adjustedRandIndex(px$GAS_cluster[both], px$GAD_cluster[both])))
print(table(GAS = px$GAS_cluster[both], GAD = px$GAD_cluster[both]))
cat('\npaper run, GAS cluster x projected major type (v015):\n'); print(table(px$GAS_cluster, pt[rownames(px), 'major']))
cat('\npaper run, GAD cluster x projected major type (v015):\n'); print(table(px$GAD_cluster, pt[rownames(px), 'major']))
cat('\nmean log-normalised GAS of marker genes per GAS cluster (paper run):\n'); print(round(p0$g$avg, 2))
cat('\nmean log-normalised GAD of marker genes per GAD cluster (paper run):\n'); print(round(p0$h$avg, 2))
sink()

sp <- function(col, title) ggplot(px, aes(array_col, -array_row, colour = .data[[col]])) + geom_point(size = 1.1, shape = 15) +
  coord_equal() + theme_void() + labs(title = title, colour = NULL) + theme(plot.title = element_text(size = 10))
um <- function(x, y, col) ggplot(px, aes(.data[[x]], .data[[y]], colour = .data[[col]])) + geom_point(size = 0.5) +
  theme_classic(base_size = 8) + labs(x = 'UMAP1', y = 'UMAP2', colour = NULL)
s_g <- summ[summ$run == 'paper' & summ$modality == 'GAS', ]; s_h <- summ[summ$run == 'paper' & summ$modality == 'GAD', ]
p <- (sp('GAD_cluster_display', sprintf('a  Hi-C (GAD), %d clusters, coherence %.2f', s_h$n_clusters, s_h$coherence)) | um('H_UMAP1', 'H_UMAP2', 'GAD_cluster')) /
     (sp('GAS_cluster_display', sprintf('b  ATAC (GAS), %d clusters, coherence %.2f', s_g$n_clusters, s_g$coherence)) | um('A_UMAP1', 'A_UMAP2', 'GAS_cluster')) +
     plot_annotation(title = sprintf('R6, Methods of Wang et al. 2026 (Seurat %s defaults)', as.character(packageVersion('Seurat'))))
ggsave(file.path(O, 'v017_r6_clusters.pdf'), p, width = 9, height = 8)
cat(readLines(file.path(O, 'v017_r6_cluster_report.txt')), sep = '\n')
