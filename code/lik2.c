/* two-state model with month- and factor-specific survival probabilities Q[T*N]; returns ll per month */
#include <math.h>
void lik2(int T,int N,const double*y,const unsigned char*ok,const unsigned char*post,const double*a,const double*Q,double pi0,double dl,double s2,double nu,double*llt){
  double c=1/(s2*(nu-2)),h=-(nu+1)/2,k0=lgamma((nu+1)/2)-lgamma(nu/2)-.5*log(M_PI*s2*(nu-2)); for(int t=0;t<T;t++)llt[t]=0;
  for(int j=0;j<N;j++){double p=1-pi0;for(int t=0;t<T;t++){long i=(long)t*N+j;if(!post[i])continue;
    if(ok[i]){double e=y[i]-a[j],d=y[i]-(1-dl)*a[j],A=p*exp(h*log1p(e*e*c)),D=(1-p)*exp(h*log1p(d*d*c)),z=A+D;llt[t]+=log(z)+k0;p=A/z;} p*=Q[i];}}}
