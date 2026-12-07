# v015: cell identities for Spatial-ATAC-Hi-C mouse brain R6 pixels by projecting their ATAC gene activity (GAS) onto
# the BICCN snATAC-seq reference of dissection slice 6 (Zu et al. 2023), as in Wang et al. 2026 Fig. 2e,f:
# Seurat CCA anchors (FindTransferAnchors, reduction = 'cca') between reference and query GAS matrices, then label
# transfer (TransferData) of the reference subclass. The paper also uses MapQuery to place pixels on the reference
# UMAP; here the reference UMAP is computed with return.model and pixels are placed on it with MapQuery.
# Labels transferred: Subclass (Allen AIT21 names, as in Zu et al.) and 'major', a 16-group coarsening of the subclass
# names made here (not the paper's list; check against Fig. 2e). Each pixel holds ~3-21 cells, so the prediction
# scores per label (prediction.score.*) are kept as a proxy for composition.
# Usage: Rscript v015_project_biccn.R <ref dir (v015_biccn_gene_matrix.py)> <R6 matrices dir (v014)> <v014 pixel clusters tsv> <out dir>
# figures are PDF: Insomnia's R has neither cairo nor X11 (no png device)
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(ggplot2); library(patchwork)})
args <- commandArgs(TRUE); R <- args[1]; Q <- args[2]; PX <- args[3]; O <- args[4]
dir.create(O, showWarnings = FALSE, recursive = TRUE); set.seed(42)

major_of <- function(s) {                                    # coarse groups from Allen subclass names
  s <- sub('^[0-9]+ ', '', s)
  rules <- c('Oligo' = '^(Oligo|MFOL|MOL|COP|NFOL)', 'OPC' = '^OPC', 'Astrocyte' = '^Astro', 'Microglia/PVM' = '^(Microglia|BAM)',
             'Vascular' = '^(Endo|VLMC|Peri|SMC|ABC)', 'Ependymal' = '^(Ependymal|CHOR|Tanycyte)',
             'L2/3 IT' = '^L2/3 IT', 'L4/5 IT' = '^L4/5 IT', 'L5 IT' = '^L5 IT', 'L6 IT' = '^L6 IT', 'L5 ET' = '^L5 ET',
             'L6 CT/L6b/NP' = '^(L6 CT|L6b|L5/6 NP|L5 NP)', 'STR D1' = '^STR D1', 'STR D2' = '^STR D2',
             'Cortical interneuron' = '^(Pvalb|Sst|Vip|Lamp5|Sncg)')
  out <- rep('Other neuron', length(s))
  for (k in rev(names(rules))) out[grepl(rules[[k]], s)] <- k
  out[grepl(' NN$', s) & out == 'Other neuron'] <- 'Other non-neuronal'
  out
}

rd <- function(d, cells_col) ReadMtx(mtx = file.path(d, 'matrix.mtx.gz'), cells = file.path(d, 'barcodes.tsv'),
                                     features = file.path(d, 'genes.tsv'), feature.column = 1, cell.column = 1)
ref_meta <- read.delim(file.path(R, 'cells.tsv')); rownames(ref_meta) <- ref_meta$CellID
ref <- CreateSeuratObject(rd(R), meta.data = ref_meta)
ref$major <- major_of(ref$Subclass)
q <- CreateSeuratObject(rd(file.path(Q, 'gas')))
genes <- intersect(rownames(ref), rownames(q))
ref <- ref[genes, ]; q <- q[genes, ]
cat(sprintf('reference %d cells, query %d pixels, %d shared genes\n', ncol(ref), ncol(q), length(genes)))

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
write.table(px, file.path(O, 'v015_r6_pixel_celltypes.tsv'), sep = '\t', quote = FALSE, row.names = FALSE)

sink(file.path(O, 'v015_r6_celltype_summary.txt'))
cat(sprintf('reference %d cells (%d subclasses), query %d pixels, %d shared genes, %d anchors\n\n', ncol(ref),
            length(unique(ref$Subclass)), ncol(q), length(genes), nrow(anc@anchors)))
cat('pixels per major type (median max prediction score):\n')
print(do.call(rbind, lapply(split(px$major_score, px$major), function(x) c(n = length(x), median_score = round(median(x), 2)))))
cat('\ntop 25 subclasses:\n'); print(head(sort(table(px$subclass), decreasing = TRUE), 25))
cat('\nGAS cluster x major type:\n'); print(table(px$GAS_cluster, px$major))
cat('\nGAD cluster x major type:\n'); print(table(px$GAD_cluster, px$major))
cat('\nreference cells per major type:\n'); print(table(ref$major))
sink()

sp <- function(col, title) ggplot(px, aes(array_col, -array_row, colour = .data[[col]])) + geom_point(size = 1.1, shape = 15) +
  coord_equal() + theme_void() + labs(title = title, colour = NULL) + theme(plot.title = element_text(size = 10))
p <- sp('major', 'e  predicted major cell type (BICCN slice 6)') |
  (ggplot(px, aes(array_col, -array_row, colour = major_score)) + geom_point(size = 1.1, shape = 15) + coord_equal() +
     theme_void() + scale_colour_viridis_c() + labs(title = 'max prediction score', colour = NULL))
if (!is.null(um)) {
  ru <- as.data.frame(Embeddings(ref, 'umap')); ru$major <- ref$major
  p <- p / (ggplot(ru, aes(umap_1, umap_2)) + geom_point(colour = 'grey85', size = 0.1) +
              geom_point(data = px, aes(refUMAP1, refUMAP2, colour = major), size = 0.6) + theme_classic(base_size = 8) +
              labs(title = 'f  pixels on the reference UMAP (MapQuery)', x = 'UMAP1', y = 'UMAP2', colour = NULL))
}
ggsave(file.path(O, 'v015_r6_celltypes.pdf'), p, width = 12, height = if (is.null(um)) 5 else 10)
cat(readLines(file.path(O, 'v015_r6_celltype_summary.txt')), sep = '\n')
