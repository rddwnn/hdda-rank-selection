############################################################################################################
#
#		  		         Regularised Gabriel cross-validation (2024)
#
############################################################################################################

#rm(list=ls(all=TRUE)) #Clean memory

Gabriel2023<-function(X){

library(MASS)
library(corpcor)
library(Matrix)

###
###Regularised SVD Josse et al. (2011)
###
regSVD11<- function(Kmiss){

Ksvd<-svd(Kmiss)
Keigenvalues<-Ksvd$d^2
Ksing.num<-length(Ksvd$d)
Keigenvalues2<-as.matrix(Keigenvalues)
variances<-matrix(0,Ksing.num,1)

for (i in 1:Ksing.num){
	if(i<Ksing.num){
	position<-i+1
	vector<-Keigenvalues2[position:Ksing.num,1]
	variances[i,1]<-mean(vector)
	}
	if(i==Ksing.num){variances[i,1]<-0}
}
variances.vec<-as.vector(variances)
regularisation<-variances.vec/Ksvd$d
regularisedD<-Ksvd$d-regularisation

## Create the result object
  ret2 <- list()

  ret2$d <- regularisedD
  ret2$u <- Ksvd$u
  ret2$v <- Ksvd$v
  return(ret2)

} ###End of regSVD11

###Critical angle Krzanowski(1987)
###Critical angle function
###
angleK87<-function(T,low.rank.matrix,m){
	#T<-scale(T)
	#low.rank.matrix<-scale(low.rank.matrix)
	svd<-svd(T)
	svd.lrm<-svd(low.rank.matrix)
	if(m>1){product.K87<-t(svd$v[,1:m])%*%svd.lrm$v[,1:m]}
	if(m==1){product.K87<-t(t(svd$v[,1]))%*%t(svd.lrm$v[,1])}
	if(m==0){product.K87<-0*t(t(svd$v[,1]))%*%t(svd.lrm$v[,1])}
	svd.K87<-svd(product.K87)
	Theta.K87<-acos(min(svd.K87$d))

	ret2 <- list()
		ret2$critic.angle <- Theta.K87
  		return(ret2)
}
###
##

###Procrustes statistic
###Procrustes statistic function - Krzanowski(2000)
##
M2Procrustes<-function(T,low.rank.matrix){
	#T<-scale(T)
	#low.rank.matrix<-scale(low.rank.matrix)
	procrustes.1<-t(T)%*%low.rank.matrix
	svd.procrustes1<-svd(procrustes.1)
	q.procrustes<-svd.procrustes1$v%*%t(svd.procrustes1$u)
	procrustes.2<-(T%*%t(T))+(low.rank.matrix%*%t(low.rank.matrix))-(2*T%*%q.procrustes%*%t(low.rank.matrix))
	M2.procrustes<-sum(diag(procrustes.2))

	ret2 <- list()
		ret2$M2Procrustes <- M2.procrustes
  		return(ret2)
	} ### End of M2Procrustes
###
##

if(ncol(X)>nrow(X)){X<-t(X)}
nfilasX<-nrow(X)
ncolX<-ncol(X)
totalelementos<-nfilasX*ncolX
indicamissingX<-is.na(X)
posicobservadosX<-which(indicamissingX != 1, TRUE) #Matriz de posiciones con observados
YGabriel<-scale(X)
Kstand<-scale(X)
Vetorpostos<-matrix(0,totalelementos,1)

	for (i1 in 1:totalelementos){

		posic_fila<-posicobservadosX[i1,1]
		posic_coluna<-posicobservadosX[i1,2]
		auxiliar3<-rbind(YGabriel[posic_fila,],YGabriel[-posic_fila,])
		auxiliar4<-cbind(auxiliar3[,posic_coluna],auxiliar3[,-posic_coluna])
		Ybarra11Posto<-auxiliar4[-1,-1]
		postoYbarra11<-matrix(rankMatrix(Ybarra11Posto))
		Vetorpostos[i1,1]<-postoYbarra11
		} # Fin de for (i1 in 1:totalelementos){
fmax<-min(Vetorpostos)
PRESS<-matrix(0,fmax+1,12)

for (f in 0:fmax){

if(f==0){
	PRESS0<-matrix(0, nfilasX, ncolX)
	for (j in 1:ncolX){
		for (i in 1:nfilasX){
		PRESS0[i,j]<-mean(YGabriel[-i,j], na.rm=T)
		}# End of for (i in 1:n){
	} # End of for (j in 1:p){
	MatrizPrediccion<-PRESS0
} ###Fin de if(f==0){

if (f!=0){
MatrizPrediccion<-matrix(0,nfilasX,ncolX)
	for (i2 in 1:totalelementos){
		posic_linha<-posicobservadosX[i2,1]
		posic_col<-posicobservadosX[i2,2]
		auxiliar1<-rbind(YGabriel[posic_linha,],YGabriel[-posic_linha,])
		auxiliar2<-cbind(auxiliar1[,posic_col],auxiliar1[,-posic_col])
		Y1puntoTRANS<-auxiliar2[1,2:ncolX]
		Ypunto1<-auxiliar2[2:nfilasX,1]
		Ybarra11<-auxiliar2[-1,-1]

		dvs.Ybarra11<-regSVD11(Ybarra11)
		u_Ybarra11<-dvs.Ybarra11$u
		v_Ybarra11<-dvs.Ybarra11$v
		d_Ybarra11<-diag(dvs.Ybarra11$d)
		pred<-Y1puntoTRANS%*%v_Ybarra11[,1:f]%*%ginv(d_Ybarra11[1:f,1:f])%*%t(u_Ybarra11[,1:f])%*%Ypunto1
		MatrizPrediccion[posic_linha,posic_col]<-pred

	} ###End of for (i2 in 1:totalfaltantes){
} ### End of if (f!=0){

PRESSc<-mean((MatrizPrediccion-scale(X))^2)
RMSPD<-sqrt(PRESSc)
PRESS[f+1,1]<-f
PRESS[f+1,2]<-PRESSc
PRESS[f+1,11]<-RMSPD

##
### trimmed PRESS 75%
Errors<-MatrizPrediccion-Kstand
Errors.sq<-Errors^2
P75Errors<-quantile(Errors.sq,0.75, na.rm=T)
trim.Errors<-Errors.sq[Errors.sq<=P75Errors]
tPRESS<-mean(trim.Errors^2, na.rm=T)
PRESS[f+1,3]<-tPRESS
###
##

##
### trimmed PRESS 50%
P50Errors<-quantile(Errors.sq,0.50, na.rm=T)
trim.Errors2<-Errors.sq[Errors.sq<=P50Errors]
tPRESS2<-mean(trim.Errors2^2, na.rm=T)
PRESS[f+1,4]<-tPRESS2
###
##

##
###Corr2: from Gabriel (2002) between original entries and predictions
NumCorr2Gabriel<-(sum(diag(t(scale(X))%*%MatrizPrediccion)))**2
DenCoor2Gabriel<-(sum(diag(t(scale(X))%*%scale(X))))*(sum(diag(t(MatrizPrediccion)%*%MatrizPrediccion)))
Corr2.Gabriel<-NumCorr2Gabriel/DenCoor2Gabriel
PRESS[f+1,12]<-Corr2.Gabriel
###
##

##
### Procrustes statistic
M2<-round(M2Procrustes(MatrizPrediccion,Kstand)$M2Procrustes,4)
PRESS[f+1,8]<-M2
###
##

##
###Wilcoxon p-value
Wilcox<-wilcox.test(c(MatrizPrediccion), c(Kstand), paired = TRUE)$p.value
PRESS[f+1,10]<-Wilcox
###
##

##
### W Statistic Krzanowski-Kline(1995)
nrowsX<-nfilasX
ncolsX<-ncolX
	if(f>=1){
W1<-(PRESS[f,2]-PRESS[f+1,2])/(nrowsX+ncolsX-(2*f))
W2<-PRESS[f+1,2]/((nrowsX-f-1)*(ncolsX-f))
PRESS[f+1,5]<-W1/W2
###
##

##
### W robust statistic 75%
rW1<-(PRESS[f,3]-PRESS[f+1,3])/(nrowsX+ncolsX-(2*f))
rW2<-PRESS[f+1,3]/((nrowsX-f-1)*(ncolsX-f))
PRESS[f+1,6]<-rW1/rW2
###
##

##
### W robust statistic 50%
r2.W1<-(PRESS[f,4]-PRESS[f+1,4])/(nrowsX+ncolsX-(2*f))
r2.W2<-PRESS[f+1,4]/((nrowsX-f-1)*(ncolsX-f))
PRESS[f+1,7]<-r2.W1/r2.W2
###
##
##
### Critical angle
angle<-angleK87(MatrizPrediccion,Kstand, f)
PRESS[f+1,9]<-round(angle$critic.angle,4)
###
##

	} # End of if(f>=1){

} # for (f in 1:fmax){

colnames(PRESS)<-c(
"Component","PRESS", "PRESS75",
"PRESS50", "W", "W75",
"W50", "M2Procr", "AngleK87",
"Wilcoxon", "RMSPD", "corr2"
)

PRESS

##
###Choosing components by several W and PRESS variants (Arciniegas-Alarc�n et al. 2022)
###Include: Procrustes Statistic by Krzanowski(2000)
###Include: Critical angles by Krzanowski(1987)
###Include: Minimum p-value Wilcoxon test for uncertainty in predictions

MinPRESS<-min(PRESS[,2])
RowMinPRESS<-subset(PRESS,PRESS[,2]==MinPRESS)
fsuggested<-RowMinPRESS[1,1]

MinPRESS75<-min(PRESS[,3])
RowMinPRESS75<-subset(PRESS,PRESS[,3]==MinPRESS75)
fsuggested75<-RowMinPRESS75[1,1]

MinPRESS50<-min(PRESS[,4])
RowMinPRESS50<-subset(PRESS,PRESS[,4]==MinPRESS50)
fsuggested50<-RowMinPRESS50[1,1]

Wselection<- ifelse(PRESS[-1,5]>0.9,1,0)
Wcomponents<-sum(Wselection)
Wmax<-max(Wselection*PRESS[-1,1])

Wselection75<- ifelse(PRESS[-1,6]>0.9,1,0)
Wcomponents75<-sum(Wselection75)
Wmax75<-max(Wselection75*PRESS[-1,1])

Wselection50<- ifelse(PRESS[-1,7]>0.9,1,0)
Wcomponents50<-sum(Wselection50)
Wmax50<-max(Wselection50*PRESS[-1,1])

MinProcr<-min(PRESS[,8])
RowMinProcr<-subset(PRESS,PRESS[,8]==MinProcr)
fProcr<-RowMinProcr[1,1]

MinAngle<-min(PRESS[-1,9])
RowMinAngle<-subset(PRESS[-1,],PRESS[-1,9]==MinAngle)
fAngle<-min(RowMinAngle[,1])

Wilcox_subset<-subset(PRESS, PRESS[,10] >= 0.05)
if(length(Wilcox_subset)==0){fWilcox==0}
if(length(Wilcox_subset)!=0){
MinWilcoxon<-min(Wilcox_subset[,10])
RowMinWilcox<-subset(Wilcox_subset,Wilcox_subset[,10]==MinWilcoxon)
fWilcox<-min(RowMinWilcox[,1])
}

Maximacorr2<-max(PRESS[-1,12])
FilaconMaximacorr2<-subset(PRESS,PRESS[,12]==Maximacorr2)
fcorr2<-FilaconMaximacorr2[1,1]

## Create the result object
  ret2 <- list()

  ret2$PRESS <- PRESS
  ret2$fPRESS <- fsuggested
  ret2$fPRESS75 <- fsuggested75
  ret2$fPRESS50 <- fsuggested50
  ret2$W <- Wcomponents
  ret2$Wmax<- Wmax
  ret2$W75 <- Wcomponents75
  ret2$W75max<- Wmax75
  ret2$W50 <- Wcomponents50
  ret2$W50max<- Wmax50
  ret2$Procr<-fProcr
  ret2$Angle<-fAngle
  ret2$Wilcoxon<-fWilcox
  ret2$corr2<-fcorr2

  return(ret2)


} # End of Gabriel2023<-{

##
### dataset for testing
##

###Dataset - Krzanowski(1988)
K<-matrix(c(
77.3,	13.0,	9.7,	1.5,	6.4,
82.5,	10.0,	7.5,	1.5,	6.5,
66.9,	20.6,	12.5,	2.3,	7.0,
47.2,	33.8,	19.0,	2.8,	5.8,
65.3,	20.5,	14.2,	1.9,	6.9,
83.3,	10.0,	6.7,	2.2,	7.0,
81.6,	12.7,	5.7,	2.9,	6.7,
47.8,	36.5,	15.7,	2.3,	7.2,
48.6,	37.1,	14.3,	2.1,	7.2,
61.6,	25.5,	12.9,	1.9,	7.3,
58.6,	26.5,	14.9,	2.4,	6.7,
69.3,	22.3,	8.4,	4.0,	7.0,
61.8,	30.8,	7.4,	2.7,	6.4,
67.7,	25.3,	7.0,	4.8,	7.3,
57.2,	31.2,	11.6,	2.4,	6.5,
67.2,	22.7,	10.1,	3.3,	6.2,
59.2,	31.2,	9.6,	2.4,	6.0,
80.2,	13.2,	6.6,	2.0,	5.8,
82.2,	11.1,	6.7,	2.2,	7.2,
69.7,	20.7,	9.6,	3.1,	5.9
), nrow=20, ncol=5, byrow=T)

Gabriel2023(K)
