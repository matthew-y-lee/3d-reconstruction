# v016: why the v014 R6 clusters (Fig. 2a,b recipe: LogNormalize -> HVG -> scale -> PCA -> Louvain) are spatially
# salt-and-pepper, and which depth-robust variant recovers anatomical regions. The R6 pixels have strong row/column
# (DBiT channel) depth stripes (~10x fewer reads in some barcode rows/columns), which the plain recipe clusters on.
# Variants, each on GAS and GAD, Louvain resolution chosen to give the paper's 7 (GAS) / 8 (GAD) clusters:
#   lognorm      : the v014 recipe (reference)
#   regress      : as lognorm, ScaleData regressing out log10 counts
#   sct          : SCTransform (depth modelled per gene)
#   lsi          : TF-IDF + SVD (Signac-style ATAC LSI), component 1 (depth) dropped, dims 2:30
#   lsi_rc       : lsi, with each component's per-barcode-row and per-barcode-column means removed (channel effects)
# Spatial coherence score: fraction of 4-neighbour pixel pairs with the same label (random labels with the same sizes
# give the 'chance' value). Also |Spearman| of each embedding's first 10 components with depth.
# Usage: Rscript v016_cluster_variants.R <v014 matrices dir> <out dir>
# figures are PDF: Insomnia's R has neither cairo nor X11
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(ggplot2); library(patchwork); library(irlba)})
args <- commandArgs(TRUE); M <- args[1]; O <- args[2]; dir.create(O, showWarnings = FALSE, recursive = TRUE)
set.seed(42)
qc <- read.delim(file.path(M, 'pixel_qc.tsv'), row.names = 1)

coherence <- function(lab, xy) {
  key <- paste(xy[, 1], xy[, 2]); idx <- setNames(seq_along(key), key)
  same <- c(); for (d in list(c(0, 1), c(1, 0))) {
    j <- idx[paste(xy[, 1] + d[1], xy[, 2] + d[2])]; ok <- !is.na(j); same <- c(same, lab[ok] == lab[j[ok]])
  }
  mean(same)
}
pick <- function(s, red, dims, target) {
  s <- FindNeighbors(s, reduction = red, dims = dims, verbose = FALSE); best <- NULL
  for (r in seq(0.05, 2, by = 0.05)) {
    s <- FindClusters(s, resolution = r, random.seed = 42, verbose = FALSE)
    if (length(levels(Idents(s))) == target) { best <- r; break }
  }
  if (is.null(best)) best <- 1
  s <- FindClusters(s, resolution = best, random.seed = 42, verbose = FALSE)
  list(cl = as.character(Idents(s)), res = best)
}
remove_rc <- function(E, xy) {                                 # remove per-row and per-column means of each component
  for (it in 1:3) for (k in 1:2) { g <- factor(xy[, k]); E <- E - apply(E, 2, function(v) ave(v, g)) }
  E
}

res <- list(); summ <- data.frame()
for (mod in c('gas', 'gad')) {
  target <- if (mod == 'gas') 7 else 8
  X <- ReadMtx(mtx = file.path(M, mod, 'matrix.mtx.gz'), cells = file.path(M, mod, 'barcodes.tsv'),
               features = file.path(M, mod, 'genes.tsv'), feature.column = 1, cell.column = 1)
  xy <- as.matrix(qc[colnames(X), c('array_row', 'array_col')]); depth <- log10(colSums(X))
  s0 <- CreateSeuratObject(X); s0$ldepth <- depth
  s <- NormalizeData(s0, verbose = FALSE); s <- FindVariableFeatures(s, verbose = FALSE)
  emb <- list()
  a <- ScaleData(s, verbose = FALSE); a <- RunPCA(a, npcs = 30, verbose = FALSE); emb$lognorm <- list(a, 'pca', 1:30)
  b <- ScaleData(s, vars.to.regress = 'ldepth', verbose = FALSE); b <- RunPCA(b, npcs = 30, verbose = FALSE); emb$regress <- list(b, 'pca', 1:30)
  c <- tryCatch({ c <- SCTransform(s0, verbose = FALSE); RunPCA(c, npcs = 30, verbose = FALSE) }, error = function(e) { cat('SCT failed:', conditionMessage(e), '\n'); NULL })
  if (!is.null(c)) emb$sct <- list(c, 'pca', 1:30)
  # TF-IDF (Signac RunTFIDF method 1) on the top 25% most-detected genes, then truncated SVD
  keep <- rowSums(X > 0) >= quantile(rowSums(X > 0), 0.75)
  tf <- t(t(X[keep, ]) / colSums(X)); idf <- ncol(X) / rowSums(X[keep, ])
  tfidf <- log1p(tf * idf * 1e4)
  sv <- irlba(t(tfidf), nv = 30); L <- sv$u %*% diag(sv$d); rownames(L) <- colnames(X); colnames(L) <- paste0('LSI_', 1:30)
  L <- scale(L)                                                 # standardise components
  d <- s0; d[['lsi']] <- CreateDimReducObject(L, key = 'LSI_', assay = 'RNA'); emb$lsi <- list(d, 'lsi', 2:30)
  Lr <- remove_rc(L, xy); colnames(Lr) <- paste0('LSIRC_', 1:30)
  e <- s0; e[['lsirc']] <- CreateDimReducObject(Lr, key = 'LSIRC_', assay = 'RNA'); emb$lsi_rc <- list(e, 'lsirc', 2:30)
  for (v in names(emb)) {
    o <- emb[[v]]; p <- pick(o[[1]], o[[2]], o[[3]], target)
    E <- Embeddings(o[[1]], o[[2]])[, o[[3]][1:10]]
    dc <- max(abs(apply(E, 2, function(z) cor(z, depth, method = 'spearman'))))
    ch <- mean(replicate(20, coherence(sample(p$cl), xy)))
    summ <- rbind(summ, data.frame(modality = mod, variant = v, n_clusters = length(unique(p$cl)), resolution = p$res,
                                   coherence = round(coherence(p$cl, xy), 3), chance = round(ch, 3), max_abs_rho_depth_top10 = round(dc, 2)))
    res[[paste(mod, v)]] <- data.frame(barcode = colnames(X), row = xy[, 1], col = xy[, 2], cluster = p$cl, modality = mod, variant = v)
  }
}
write.table(summ, file.path(O, 'v016_r6_variant_summary.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)
all <- do.call(rbind, res)
write.table(all, file.path(O, 'v016_r6_variant_clusters.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)
print(summ)
pl <- lapply(names(res), function(k) { d <- res[[k]]; sm <- summ[summ$modality == d$modality[1] & summ$variant == d$variant[1], ]
  ggplot(d, aes(col, -row, colour = cluster)) + geom_point(size = 0.7, shape = 15) + coord_equal() + theme_void() +
    theme(legend.position = 'none', plot.title = element_text(size = 8)) +
    labs(title = sprintf('%s %s  coh %.2f (chance %.2f)', toupper(d$modality[1]), d$variant[1], sm$coherence, sm$chance)) })
ggsave(file.path(O, 'v016_r6_variants.pdf'), wrap_plots(pl, ncol = 5), width = 16, height = 7)
