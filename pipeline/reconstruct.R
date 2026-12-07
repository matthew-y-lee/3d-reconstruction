# Same as FLAMINGO_reconstruct.R (same FLAMINGO parameters), but reads .txt.gz inputs,
# uses a configurable thread count and skips cells that already have results (resumable).
library(tFlamingorLite)
args <- commandArgs(T)
outputs_folder = args[1]; chr_name = args[2]; low_res = args[3]; high_res = args[4]
nThread = as.integer(args[5])
n = length(dir(paste0(outputs_folder,'/high_res_contact_maps_FLAMINGO'), pattern='^IF_Cell_[0-9]+[.]txt[.]gz$'))
res_dir = paste0(outputs_folder,"/Tensor-FLAMINGO_results")
dir.create(res_dir, showWarnings = FALSE)
for (idx in 1:n) {
  out_file = paste0(res_dir,"/Cell_",idx,".txt")
  if (file.exists(out_file)) { print(paste('skip', idx)); next }
  t0 = Sys.time()
  f = function(r, k) paste0(outputs_folder,"/",r,"_res_contact_maps_FLAMINGO/",k,"_Cell_",idx,".txt.gz")
  res <- tFlamingorLite::tflamingo.main_func(outputs_folder, idx, f("high","PD"), f("high","IF"),
                                             f("low","PD"), f("low","IF"),
                                             domain_res=low_res, frag_res=high_res,
                                             chr_name=chr_name, nThread=nThread,
                                             sample_rate=0.75, lambda=10, max_dist=0.01,
                                             error_threshold=1e-3, max_iter=500)
  write.table(res, file=out_file, sep="\t", col.names=TRUE, row.names=FALSE)
  print(paste('cell', idx, 'done in', format(Sys.time()-t0)))
}
