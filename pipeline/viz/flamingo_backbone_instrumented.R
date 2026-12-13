# Re-runs FLAMINGO's backbone (domain-level) reconstruction, i.e. the low-rank matrix
# completion that follows Tensor-FLAMINGO's tensor completion, and records the 3D
# coordinates P after every gradient iteration of the sub-problem.
#
# Same steps as tFlamingorLite::flamingo.reconstruct_structure_worker (gram matrix of the
# squared PD, sampled measurement set omega, BB gradient descent on P with q = 3), with
# the sub_prob loop copied verbatim except for the recording. FLAMINGO starts from
# random coordinates, so a fixed seed is used: the end result matches the original run
# only up to that randomness.
#
# Usage: Rscript flamingo_backbone_instrumented.R <low_res_contact_maps_FLAMINGO dir> <out dir> <nThread> [cells, e.g. 1:19]
suppressMessages({library(tFlamingorLite); library(parallel); library(Matrix)})
args <- commandArgs(TRUE)
in_dir <- args[1]; out_dir <- args[2]; nThread <- as.integer(args[3])
cells <- if (length(args) >= 4) eval(parse(text = args[4])) else 1:19
sw <- 0.75; lambda <- 10; max_dist <- 0.01
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ns <- asNamespace('tFlamingorLite')
cal_proj <- ns$cal_proj; cal_proj_diag <- ns$cal_proj_diag; grad <- ns$grad
convert_index <- ns$convert_index

sub_prob_rec <- function(gamma,cl,b,d,omega,omega_diag,func_list,func_list_diag,all_elements,all_elements_diag,n,q,lambda,r){
  P_p <- matrix(rnorm(n*q),n,q)
  P_pp <- matrix(rnorm(n*q),n,q)
  error <- 10
  iter <- 1
  rec <- list(); log <- data.frame()
  while(error>1e-3){
    s = P_p-P_pp
    if(iter > 1){
      g_2 <- g_1
      g_1 <- grad(P_p,gamma,b,d,omega,omega_diag,func_list,func_list_diag,all_elements,all_elements_diag,n,cl,lambda,r)
    }else{
      g_1 = grad(P_p,gamma,b,d,omega,omega_diag,func_list,func_list_diag,all_elements,all_elements_diag,n,cl,lambda,r)
      g_2 <- grad(P_pp,gamma,b,d,omega,omega_diag,func_list,func_list_diag,all_elements,all_elements_diag,n,cl,lambda,r)
    }
    y <- g_1 - g_2
    s = as.matrix(s); y = as.matrix(y)
    t_k = (sum(diag(t(s)%*%s)))/(sum(diag(t(s)%*%y)))
    P_n <- as.matrix(P_p-t_k*g_1)
    P_pp <- P_p
    P_p <- P_n
    error <- norm(P_p-P_pp,"f")
    d_mat <- as.matrix(P_n%*%t(P_n))
    proj <- cal_proj(omega,d_mat)
    loss <- sum(diag(d_mat))+r/2*norm(proj-b+gamma,"2")^2
    rec[[iter]] <- P_n
    log <- rbind(log, data.frame(iter=iter, coord_change=error, loss=loss,
                                 rel_fit_err=sqrt(sum((proj-b)^2))/sqrt(sum(b^2))))
    iter <- iter+1
    if(iter>200) break
  }
  list(P=rec, log=log)
}

run_cell <- function(idx){
  set.seed(idx)
  f <- function(k) file.path(in_dir, paste0(k, '_Cell_', idx, '.txt.gz'))
  input_if <- as.matrix(read.table(f('IF'))); pd <- as.matrix(read.table(f('PD')))
  # --- identical to flamingo.reconstruct_structure_worker ---
  input_if[which(is.na(input_if))] <- NA
  pd <- pd^2
  pd[which(pd==Inf|is.na(pd))] <- 3
  diag(pd) <- 0
  n <- dim(pd)[1]
  H = Diagonal(x=rep(1,n))-1/n*rep(1,n)%*%t(rep(1,n))
  M <- as.matrix(-1/2*H%*%pd%*%H)
  cl <- makeCluster(nThread)
  input_if <- as(as.matrix(input_if),'sparseMatrix')
  col_j = findInterval(seq(input_if@x)-1,input_if@p[-1])+1
  row_i = input_if@i+1
  df = data.frame(row_i,col_j,x_x=input_if@x)
  omega <- as.matrix(subset(df[,1:2],df[,3] > 0 & df[,1] != df[,2]))
  n_omega <- dim(omega)[1]
  diag_term <- which(omega[,2]-omega[,1]==1)
  omega_diag = omega[diag_term,]
  omega <- omega[unique(c(diag_term,sample(1:n_omega,sw*n_omega))),]
  assign('omega', omega, envir = globalenv())
  n_omega <- dim(omega)[1]
  if(length(diag_term)==1){ omega_diag = matrix(omega_diag,ncol=2) }
  n_omega_diag <- nrow(omega_diag)
  clusterExport(cl,c("omega","omega_diag"),envir=environment())
  clusterExport(cl,"convert_index",envir=environment())
  w_list<- parLapply(cl,1:n_omega,function(x){cbind(convert_index(omega[x,]),x)})
  tmp_w_list <- do.call(rbind,w_list)
  all_elements <- unique(data.frame(tmp_w_list[,1:2]))
  loc <- prodlim::row.match(data.frame(tmp_w_list[,1:2]),all_elements)
  func_list <- split(data.frame(tmp_w_list[,c(3,4)]),loc)
  clusterExport(cl,"func_list",envir=environment())
  w_diag_list<- parLapply(cl,1:n_omega_diag,function(x){cbind(convert_index(omega_diag[x,]),x)})
  tmp_w_list <- do.call(rbind,w_diag_list)
  all_elements_diag <- unique(data.frame(tmp_w_list[,1:2]))
  loc <- prodlim::row.match(data.frame(tmp_w_list[,1:2]),all_elements_diag)
  func_list_diag <- split(data.frame(tmp_w_list[,c(3,4)]),loc)
  b = cal_proj(omega,M)
  d = pmin(cal_proj_diag(omega_diag,M), max_dist)
  res <- sub_prob_rec(rep(0,n_omega),cl,b,d,omega,omega_diag,func_list,func_list_diag,
                      all_elements,all_elements_diag,n,3,lambda,1)
  stopCluster(cl)
  # --- save: coordinates per iteration (iter, bin, x, y, z), the log, and omega ---
  P <- do.call(rbind, lapply(seq_along(res$P), function(t) cbind(t, 1:n, res$P[[t]])))
  colnames(P) <- c('iter','bin','x','y','z')
  write.table(P, gzfile(file.path(out_dir, paste0('P_Cell_', idx, '.tsv.gz'))), sep='\t', row.names=FALSE, quote=FALSE)
  write.table(res$log, file.path(out_dir, paste0('log_Cell_', idx, '.tsv')), sep='\t', row.names=FALSE, quote=FALSE)
  write.table(omega, file.path(out_dir, paste0('omega_Cell_', idx, '.tsv')), sep='\t', row.names=FALSE, col.names=FALSE)
  cat(sprintf('cell %d: n=%d |omega|=%d iterations=%d final rel fit err=%.4f\n', idx, n, n_omega,
              nrow(res$log), tail(res$log$rel_fit_err, 1)))
}
for (idx in cells) { t0 <- Sys.time(); run_cell(idx); print(Sys.time() - t0) }
