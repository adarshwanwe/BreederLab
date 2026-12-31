
# Independent R reference values for the BreederLab validation on published trials.
# Uses base R (lm, anova, prcomp, hclust), emmeans, lme4, nlme and agricolae only;
# shares no code with BreederLab. Run in the folder that holds data/.
suppressPackageStartupMessages({library(emmeans); library(lme4); library(nlme); library(agricolae)})
emm_options(lmer.df = "asymptotic", msg.interaction = FALSE)
rd <- function(n) { d <- read.csv(file.path("data", paste0(n, ".csv")), stringsAsFactors = FALSE)
  for (v in c("gen","trt","rate","block","rep","env","loc","iblock")) if (v %in% names(d)) d[[v]] <- factor(as.character(d[[v]])); d }
out <- list()
add <- function(ds, tr, group, q, lab, val) out[[length(out)+1]] <<- data.frame(dataset=ds, trait=tr, group=group, quantity=q, label=as.character(lab), r_value=as.numeric(val))
arow <- function(ds, tr, a, i, nm) for (z in list(c("df","Df"),c("ss","Sum Sq"),c("ms","Mean Sq"),c("F","F value"),c("p","Pr(>F)")))
  add(ds, tr, "ANOVA", paste0(z[1], "_", nm), "", a[i, z[2]])
head4 <- function(ds, tr, f, y) { m <- deviance(f)/df.residual(f)
  add(ds,tr,"ANOVA","df_error","",df.residual(f)); add(ds,tr,"ANOVA","ms_error","",m)
  add(ds,tr,"ANOVA","grand_mean","",mean(y)); add(ds,tr,"ANOVA","cv","",100*sqrt(m)/mean(y)); m }
gp <- function(ds, tr, s2g, s2e, xb, k = 2.06) { s2p <- s2g+s2e; h <- s2g/s2p
  v <- c(gcv=100*sqrt(s2g)/xb, pcv=100*sqrt(s2p)/xb, ecv=100*sqrt(s2e)/xb, h2=h, ga=k*sqrt(s2p)*h, gam=100*k*sqrt(s2p)*h/xb)
  for (n in names(v)) add(ds,tr,"Genetic parameters",n,"",v[n]) }
pse <- function(V) { d <- diag(V); S <- sqrt(outer(d,d,"+") - 2*V); S }
low <- function(S) S[lower.tri(S)]

## CRD -------------------------------------------------------------------------
d <- rd("cochran.crd"); ds <- "cochran.crd"; f <- lm(inf ~ trt, d); a <- anova(f); m <- head4(ds,"inf",f,d$inf)
arow(ds,"inf",a,1,"geno"); e <- emmeans(f,"trt"); es <- as.data.frame(e)
add(ds,"inf","Means","mean",es$trt,es$emmean); add(ds,"inf","Means","se_mean",es$trt,es$SE)
s <- low(pse(vcov(e))); q <- qt(.975, df.residual(f))
for (z in list(c("mean over all pairs",mean(s)),c("min over all pairs",min(s)),c("max over all pairs",max(s)))) {
  add(ds,"inf","SE(d), CD","sed",paste0("between two genotypes (",z[1],")"),z[2]); add(ds,"inf","SE(d), CD","cd",paste0("between two genotypes (",z[1],")"),q*as.numeric(z[2])) }
n <- table(d$trt); k <- (sum(n)-sum(n^2)/sum(n))/(length(n)-1); s2g <- (a[1,"Mean Sq"]-m)/k
add(ds,"inf","Variance components","k","",k); add(ds,"inf","Variance components","s2g","",s2g); gp(ds,"inf",s2g,m,mean(d$inf))

## RCBD ------------------------------------------------------------------------
rcbd <- function(ds, d, g, b, y) { f <- lm(reformulate(c(b,g), y), d); a <- anova(f); m <- head4(ds,y,f,d[[y]])
  arow(ds,y,a,1,"block"); arow(ds,y,a,2,"geno"); e <- emmeans(f,g); es <- as.data.frame(e); r <- nlevels(d[[b]])
  add(ds,y,"Means","mean",es[[g]],es$emmean); add(ds,y,"Means","se_mean",es[[g]],es$SE)
  l <- LSD.test(d[[y]], d[[g]], df.residual(f), m, console=FALSE)            # agricolae
  add(ds,y,"SE(d), CD","sed","between two genotypes", mean(low(pse(vcov(e))))); add(ds,y,"SE(d), CD","cd","between two genotypes", l$statistics$LSD)
  vc <- as.data.frame(VarCorr(lmer(reformulate(c(b,paste0("(1|",g,")")), y), d, control=lmerControl(optimizer="bobyqa",optCtrl=list(rhoend=1e-10)))))
  add(ds,y,"Variance components","k","",r); s2g <- vc$vcov[vc$grp==g]           # REML = ANOVA estimator (balanced)
  add(ds,y,"Variance components","s2g","",s2g); gp(ds,y,(a[2,"Mean Sq"]-m)/r,m,mean(d[[y]])) }
rcbd("gomez.seedrate", rd("gomez.seedrate"), "rate", "rep", "yield")
TR <- c("yield","height","lodging","size","protein","oil"); soy <- rd("australia.soybean")
for (y in TR) rcbd("australia.soybean", soy, "gen", "env", y)

## Augmented -------------------------------------------------------------------
aug <- function(ds, d, b, y, checks) { d <- droplevels(d[!is.na(d[[y]]),]); d$B <- d[[b]]; d$Y <- d[[y]]; d$chk <- d$gen %in% checks
  d$grp <- factor(ifelse(d$chk, "check", "test")); cg <- factor(ifelse(d$chk, as.character(d$gen), "TEST")); d$cg <- cg
  f <- lm(Y ~ B + gen, d); m <- head4(ds,y,f,d$Y); a <- anova(f); b2 <- anova(lm(Y ~ gen + B, d))
  arow(ds,y,a,1,"block_ign"); arow(ds,y,a,2,"trt_adj"); arow(ds,y,b2,1,"trt_ign"); arow(ds,y,b2,2,"block_adj")
  # checks after blocks: check contrasts coded zero for tests
  Xc <- matrix(0, nrow(d), length(checks)-1); Xc[d$chk,] <- model.matrix(~ droplevels(gen), d[d$chk,], contrasts.arg=list(`droplevels(gen)`="contr.sum"))[,-1]
  s1 <- anova(lm(Y ~ B + Xc + grp + gen, d)); s2 <- anova(lm(Y ~ grp + Xc + gen, d)); dfe <- df.residual(f)
  part <- function(z, i, nm) { ms <- z[i,"Mean Sq"]; F <- ms/m; v <- c(df=z[i,"Df"],ss=z[i,"Sum Sq"],ms=ms,F=F,p=pf(F,z[i,"Df"],dfe,lower.tail=FALSE)); for (q in names(v)) add(ds,y,"ANOVA",paste0(q,"_",nm),"",v[q]) }
  part(s1,2,"check_adj"); part(s1,3,"tvc_adj"); part(s1,4,"test_adj"); part(s2,1,"tvc_ign"); part(s2,2,"check_ign"); part(s2,3,"test_ign")
  e <- emmeans(f,"gen"); es <- as.data.frame(e); add(ds,y,"Means","mean",es$gen,es$emmean); add(ds,y,"Means","se_mean",es$gen,es$SE)
  S <- pse(vcov(e)); g <- as.character(es$gen); ic <- g %in% checks; bl <- as.character(d$B[match(g, as.character(d$gen))])
  I <- which(lower.tri(S), arr.ind=TRUE); i <- I[,1]; j <- I[,2]
  ty <- ifelse(ic[i]&ic[j],"two checks",ifelse(ic[i]|ic[j],"test vs check",ifelse(bl[i]==bl[j],"two tests, same block","two tests, different blocks")))
  w <- tapply(S[I], ty, mean); for (n in names(w)) { add(ds,y,"SE(d), CD","sed",n,w[n]); add(ds,y,"SE(d), CD","cd",n,qt(.975,dfe)*w[n]) }
  # exact coefficient of the test variance in E(MS test) by projection matrices
  P <- function(X) { q <- qr(X); Q <- qr.Q(q)[, seq_len(q$rank), drop=FALSE]; Q }
  Q0 <- P(cbind(model.matrix(~ B, d), Xc, d$chk)); Z <- model.matrix(~ gen - 1, d)[, !(levels(d$gen) %in% checks)]
  k <- (sum(Z^2) - sum(crossprod(Q0, Z)^2)) / s1[4,"Df"]
  s2g <- (s1[4,"Mean Sq"]-m)/k; add(ds,y,"Variance components","k","",k); add(ds,y,"Variance components","s2g","",s2g)
  if (s2g > 0) gp(ds,y,s2g,m,mean(es$emmean[!ic])) else for (z in 1) NULL
  list(d=d, m=m, dfe=dfe) }
kl <- rd("kling.augmented"); aug("kling.augmented", kl, "block", "tsw", c("G89","G90","G91"))
be <- rd("belamkar.augmented"); for (L in setdiff(levels(be$loc),"Alliance")) aug(paste0("belamkar:",L), be[be$loc==L,], "iblock", "yield", c("Camelot","Freeman","GOODSTREAK"))
# second, dedicated reference: agricolae::DAU.test (Federer's augmented blocks)
dau <- DAU.test(kl$block, kl$gen, kl$tsw, method="lsd", console=FALSE)
write.csv(data.frame(gen=rownames(dau$means), dau$means), "dau_means.csv", row.names=FALSE); sink("dau_other.txt"); print(dau$statistics); print(dau$SE.difference); print(dau$parameters); sink()

## Alpha lattice ---------------------------------------------------------------
alpha <- function(ds) { d <- rd(ds); y <- "yield"; d$rb <- factor(paste(d$rep, d$block)); f <- lm(yield ~ rep + rb + gen, d); a <- anova(f); m <- head4(ds,y,f,d$yield)
  a2 <- anova(lm(yield ~ rep + gen + rb, d)); arow(ds,y,a,1,"rep"); arow(ds,y,a,2,"block_ign"); arow(ds,y,a,3,"geno_adj"); arow(ds,y,a2,2,"geno_ign"); arow(ds,y,a2,3,"block_adj")
  ctl <- lmerControl(optimizer="bobyqa", optCtrl=list(rhoend=1e-10, maxfun=1e5))
  m1 <- lmer(yield ~ rep + gen + (1|rb), d, control=ctl); e <- emmeans(m1,"gen"); es <- as.data.frame(e); V <- as.matrix(vcov(e))
  add(ds,y,"Means","blue_reml",es$gen,es$emmean); add(ds,y,"Means","blue_se",es$gen,es$SE)
  nst <- lm(yield ~ rep/block + gen, d); cf <- function(g) { n <- d[!duplicated(d$rb),]; n$gen <- factor(g, levels(d$gen)); mean(tapply(predict(nst, n), n$rep, mean)) }
  add(ds,y,"Means","mean_intra",levels(d$gen),suppressWarnings(sapply(levels(d$gen), cf)))
  v1 <- mean(low(pse(V))^2); s1 <- low(pse(V)); dfe <- df.residual(f)
  contr <- "contr.treatment"; b <- which(names(coef(f)) %in% paste0("gen", levels(d$gen))); Vf <- vcov(f)[names(coef(f))[b],names(coef(f))[b]]; Vf <- rbind(0,cbind(0,Vf)); si <- low(pse(Vf))
  L2 <- "two genotypes (REML BLUEs, blocks random)"; L3 <- "two genotypes (intra-block, blocks fixed)"
  add(ds,y,"SE(d), CD","sed",L2,sqrt(mean(s1^2))); add(ds,y,"SE(d), CD","cd",L2,qt(.975,dfe)*sqrt(mean(s1^2))); add(ds,y,"SE(d), CD","sed",L3,sqrt(mean(si^2))); add(ds,y,"SE(d), CD","cd",L3,qt(.975,dfe)*sqrt(mean(si^2)))
  m2 <- lmer(yield ~ rep + (1|gen) + (1|rb), d, control=ctl); vc <- as.data.frame(VarCorr(m2)); g2 <- vc$vcov[vc$grp=="gen"]; e2 <- vc$vcov[vc$grp=="Residual"]; r2 <- vc$vcov[vc$grp=="rb"]
  for (z in list(c("s2g_reml",g2),c("s2e_reml",e2),c("s2b_reml",r2))) add(ds,y,"Variance components",z[1],"",z[2])
  u <- ranef(m2)$gen; add(ds,y,"Means","blup",rownames(u),u[,1])
  # prediction error variance of BLUP differences from the mixed-model equations
  X <- model.matrix(~ rep, d); Zg <- model.matrix(~ gen-1, d); Zb <- model.matrix(~ rb-1, d); W <- cbind(X,Zg,Zb)
  C <- crossprod(W)/e2; p <- ncol(X); n <- ncol(Zg); C <- C + diag(c(rep(0,p),rep(1/g2,n),rep(1/r2,ncol(Zb)))); Ci <- solve(C)[p+1:n,p+1:n]; vb <- mean(low(pse(Ci))^2)
  add(ds,y,"Variance components","vbar_blue","",v1); add(ds,y,"Variance components","vbar_blup","",vb)
  add(ds,y,"Genetic parameters","h2_cullis","",1-vb/(2*g2)); add(ds,y,"Genetic parameters","h2_piepho_mohring","",g2/(g2+v1/2))
  Q0 <- { q <- qr(model.matrix(~ rb, d)); qr.Q(q)[,seq_len(q$rank)] }; k <- (sum(Zg^2)-sum(crossprod(Q0,Zg)^2))/a[3,"Df"]
  add(ds,y,"Variance components","k","",k); add(ds,y,"Variance components","s2g_h3","",(a[3,"Mean Sq"]-m)/k)
  bs <- length(unique(d$gen))/(nlevels(d$rb)/nlevels(d$rep)); P <- with(d, PBIB.test(rb, gen, rep, yield, k=bs, method="REML", test="lsd", console=FALSE))
  l <- lme(yield ~ gen, random=~1|rep/rb, data=d, method="REML", control=lmeControl(msTol=1e-12,tolerance=1e-10,returnObject=TRUE)); V <- vcov(l); V <- rbind(0,cbind(0,V[-1,-1])); sp <- low(pse(V)); s2 <- l$sigma^2
  add(ds,y,"Means","mean_pbib",rownames(P$means),P$means[,2])
  F <- anova(l, type="marginal")["gen","F-value"]
  add(ds,y,"PBIB.test","error_ms","",s2); add(ds,y,"PBIB.test","genotype_F","",F); add(ds,y,"PBIB.test","sed","",mean(sp)); add(ds,y,"PBIB.test","cd","",qt(.975,dfe)*mean(sp)); add(ds,y,"PBIB.test","cv_percent","",100*sqrt(s2)/mean(d$yield))
  L1 <- "two genotypes (AdarshAlphaLattice / PBIB.test: mean pairwise SE)"; add(ds,y,"SE(d), CD","sed",L1,mean(sp)); add(ds,y,"SE(d), CD","cd",L1,qt(.975,dfe)*mean(sp))
  gp(ds,y,g2,s2,mean(d$yield)); print(P$statistics); print(head(P$means)); print(P$ANOVA) }
alpha("john.alpha"); alpha("burgueno.alpha")

## Multi-trait analyses (soybean, environments as complete blocks) ----------------
ds <- "australia.soybean"; Y <- as.matrix(soy[,TR]); r <- nlevels(soy$env); mf <- manova(Y ~ env + gen, soy); SS <- summary(mf)$SS
MG <- SS$gen/(nlevels(soy$gen)-1); ME <- SS$Residuals/mf$df.residual; Sg <- (MG-ME)/r; Sp <- Sg+ME; Rg <- cov2cor(Sg); Rp <- cov2cor(Sp); Re <- cov2cor(ME)
M <- sapply(TR, function(y) tapply(soy[[y]], soy$gen, mean)); Rm <- cor(M); n <- nrow(M)
pr <- 2*pt(-abs(Rp*sqrt((n-2)/(1-Rp^2))), n-2)
for (i in 2:6) for (j in 1:(i-1)) for (z in list(list("rg",Rg),list("rp",Rp),list("re",Re),list("r_means",Rm),list("p_rp",pr))) add(ds,"six traits","Correlations",z[[1]],paste0(TR[j],"-",TR[i]),z[[2]][i,j])
for (z in list(list("genotypic",Rg),list("phenotypic",Rp))) { p <- solve(z[[2]][-1,-1], z[[2]][-1,1]); add(ds,"six traits","Path analysis",paste0("direct_",z[[1]]),TR[-1],p); add(ds,"six traits","Path analysis",paste0("residual_",z[[1]]),"",sqrt(1-sum(p*z[[2]][-1,1]))) }
pc <- prcomp(M, scale.=TRUE); add(ds,"six traits","PCA","eigenvalue",1:6,pc$sdev^2); for (y in TR) add(ds,"six traits","PCA","abs_loading",paste0(y,":",1:6),abs(pc$rotation[y,]))
D <- sapply(rownames(M), function(g) mahalanobis(M, M[g,], ME)); I <- which(lower.tri(D),arr.ind=TRUE); nm <- rownames(M)
add(ds,"six traits","Mahalanobis D2","D2",paste0(pmin(nm[I[,1]],nm[I[,2]]),"-",pmax(nm[I[,1]],nm[I[,2]])),D[I])
hc <- cutree(hclust(dist(scale(M)),"ward.D2"),5); write.csv(data.frame(genotype=names(hc),cluster=hc),"r_ward.csv",row.names=FALSE)
R <- do.call(rbind,out); R$r_value <- formatC(R$r_value,digits=17,format="g"); write.csv(R,"r_values.csv",row.names=FALSE)
cat(nrow(R),"values\n"); print(R.version.string); for (p in c("emmeans","lme4","nlme","agricolae")) cat(p, as.character(packageVersion(p)), "\n")

