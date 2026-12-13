# v017: Fig. 2e,f cell typing of R6 per the Methods of Wang et al. 2026 with Seurat 5.1.0, at the paper's label level.
# The paper's cell types are Allen Brain Cell atlas (AIT21, Yao et al. 2023) CLASS names (e.g. 'IT-ET Glut',
# 'CNU-LGE GABA', 'OPC-Oligo'; 16 classes for R8). Zu et al. label nuclei by AIT21 subclass, so each subclass is mapped
# to its class with the Allen taxonomy table (cluster_to_cluster_annotation_membership_pivoted.csv, ABC atlas
# WMB-taxonomy 20231215). Same projection as v015 (the Methods' three steps): (1) PCA of reference and query,
# (2) CCA transfer anchors, (3) MapQuery; label transfer of class and subclass. Reference = the v015 10% sample of
# BICCN slice 6. v015's own 16-group 'major' coarsening is replaced by class.
# Usage: Rscript v017_project_class.R <ref dir> <R6 matrices dir> <v017 pixel clusters tsv> <allen membership csv> <out dir>
lib51 <- Sys.getenv('LIB51'); if (nzchar(lib51)) .libPaths(c(lib51, .libPaths()))
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(ggplot2); library(patchwork)})
args <- commandArgs(TRUE); R <- args[1]; Q <- args[2]; PX <- args[3]; AL <- args[4]; O <- args[5]
dir.create(O, showWarnings = FALSE, recursive = TRUE); set.seed(42)

al <- read.csv(AL, check.names = FALSE)
cls <- unique(al[, c('subclass', 'class')]); class_of <- setNames(sub('^[0-9]+ ', '', cls$class), cls$subclass)
rd <- function(d, cells_col) ReadMtx(mtx = file.path(d, 'matrix.mtx.gz'), cells = file.path(d, 'barcodes.tsv'),
                                     features = file.path(d, 'genes.tsv'), feature.column = 1, cell.column = 1)
ref_meta <- read.delim(file.path(R, 'cells.tsv')); rownames(ref_meta) <- ref_meta$CellID
ref <- CreateSeuratObject(rd(R), meta.data = ref_meta)
ref$major <- unname(class_of[ref$Subclass])
if (anyNA(ref$major)) { cat('subclasses without a class:', unique(ref$Subclass[is.na(ref$major)]), '\n'); ref <- ref[, !is.na(ref$major)] }
q <- CreateSeuratObject(rd(file.path(Q, 'gas')))
genes <- intersect(rownames(ref), rownames(q))
ref <- ref[genes, ]; q <- q[genes, ]
cat('Seurat', as.character(packageVersion('Seurat')), '\n'); cat(sprintf('reference %d cells, query %d pixels, %d shared genes\n', ncol(ref), ncol(q), length(genes)))

ref <- NormalizeData(ref, verbose = FALSE); ref <- FindVariableFeatures(ref, nfeatures = 2000, verbose = FALSE)
ref <- ScaleData(ref, verbose = FALSE); ref <- RunPCA(ref, npcs = 30, verbose = FALSE)
ref <- RunUMAP(ref, dims = 1:30, return.model = TRUE, verbose = FALSE, seed.use = 42)
q <- NormalizeData(q, verbose = FALSE)
anc <- FindTransferAnchors(reference = ref, query = q, features = VariableFeatures(ref), reduction = 'cca',
                           dims = 1:30, verbose = FALSE)
cat(sprintf('anchors: %d\n', nrow(anc@anchors)))
pr_sub <- TransferData(anc, refdata = ref$Subclass, weight.reduction = 'cca', dims = 1:30, verbose = FALSE)
pr_maj <- TransferData(anc, refdata = ref$major, weight.reduction = 'cca', dims = 1:30, verbose = FALSE)
q <- AddMetaData(q, data.frame(subclass = pr_sub$predicted.id, subclass_score = pr_sub$prediction.score.max,
                               major = pr_maj$predicted.id, major_score = pr_maj$prediction.score.max, row.names = colnames(q)))
um <- tryCatch({                                             # place pixels on the reference UMAP (paper: MapQuery)
  q2 <- MapQuery(anchorset = anc, query = q, reference = ref, refdata = list(major = 'major'),
                 reference.reduction = 'pca', reduction.model = 'umap', verbose = FALSE)
  Embeddings(q2, 'ref.umap')
}, error = function(e) { cat('MapQuery failed:', conditionMessage(e), '\n'); NULL })

px <- read.delim(PX); rownames(px) <- px$barcode
m <- match(rownames(px), colnames(q))                        # NA for in-tissue pixels without ATAC reads
for (k in c('subclass', 'subclass_score', 'major', 'major_score')) px[[k]] <- q@meta.data[[k]][m]
if (!is.null(um)) { mu <- match(rownames(px), rownames(um)); px$refUMAP1 <- um[mu, 1]; px$refUMAP2 <- um[mu, 2] }
sc <- pr_maj[, grepl('^prediction.score.', colnames(pr_maj)) & colnames(pr_maj) != 'prediction.score.max', drop = FALSE]
colnames(sc) <- paste0('major_score.', sub('prediction.score.', '', colnames(sc)))
px <- cbind(px, sc[match(rownames(px), rownames(pr_maj)), , drop = FALSE])
pw <- px; names(pw) <- sub('^major', 'class', names(pw))                 # 'major' holds the Allen class
write.table(pw, file.path(O, 'v017_r6_pixel_celltypes.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)

sink(file.path(O, 'v017_r6_celltype_summary.txt'))
cat(sprintf('reference %d cells (%d subclasses), query %d pixels, %d shared genes, %d anchors\n\n', ncol(ref),
            length(unique(ref$Subclass)), ncol(q), length(genes), nrow(anc@anchors)))
cat('pixels per class (median max prediction score):\n')
print(do.call(rbind, lapply(split(px$major_score, px$major), function(x) c(n = length(x), median_score = round(median(x), 2)))))
cat('\ntop 25 subclasses:\n'); print(head(sort(table(px$subclass), decreasing = TRUE), 25))
cat('\nGAS cluster x class:\n'); print(table(px$GAS_cluster, px$major))
cat('\nGAD cluster x class:\n'); print(table(px$GAD_cluster, px$major))
cat('\nreference cells per class:\n'); print(table(ref$major))
sink()

sp <- function(col, title) ggplot(px, aes(array_col, -array_row, colour = .data[[col]])) + geom_point(size = 1.1, shape = 15) +
  coord_equal() + theme_void() + labs(title = title, colour = NULL) + theme(plot.title = element_text(size = 10))
p <- sp('major', 'e  predicted cell type (Allen class; BICCN slice 6)') |
  (ggplot(px, aes(array_col, -array_row, colour = major_score)) + geom_point(size = 1.1, shape = 15) + coord_equal() +
     theme_void() + scale_colour_viridis_c() + labs(title = 'max prediction score', colour = NULL))
if (!is.null(um)) {
  ru <- as.data.frame(Embeddings(ref, 'umap')); ru$major <- ref$major
  p <- p / (ggplot(ru, aes(umap_1, umap_2)) + geom_point(colour = 'grey85', size = 0.1) +
              geom_point(data = px, aes(refUMAP1, refUMAP2, colour = major), size = 0.6) + theme_classic(base_size = 8) +
              labs(title = 'f  pixels on the reference UMAP (MapQuery)', x = 'UMAP1', y = 'UMAP2', colour = NULL))
}
ggsave(file.path(O, 'v017_r6_celltypes.pdf'), p, width = 12, height = if (is.null(um)) 5 else 10)
cat(readLines(file.path(O, 'v017_r6_celltype_summary.txt')), sep = '\n')
