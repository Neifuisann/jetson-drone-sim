/* TPS2116: mode 0 = ưu tiên VIN1 theo ngưỡng, mode 1 = nguồn cao hơn. Nguồn = áp hở mạch từng đoạn tuyến tính + R + L */
#include <math.h>
double pw(const double*p,int n,double t){ if(t<=p[0])return p[1]; for(int i=1;i<n;i++) if(t<=p[2*i]){double a=(t-p[2*i-2])/(p[2*i]-p[2*i-2]);return p[2*i-1]+a*(p[2*i+1]-p[2*i-1]);} return p[2*n-1];}
void sim(int mode,const double*P,int np,const double*U,int nu,double tcut1,double T,double I,double Vth,double Vh,double hys,double Ron,double Cb,double Co,double R1,double L1,double R2,double L2,double Imax,double*o,double*tr,int ntr){
 double dt=2e-9,v1=pw(P,np,0),v2=pw(U,nu,0),w1=v1,w2=v2,vo,i1=0,i2=0,ts=-1,lo=9,hi=0; int sel=(mode==0||v1>v2)?1:2,on=1,n=0; vo=(sel==1?v1:v2)-I*.15; long N=T/dt; int blk=0,k2=0;
 if(sel==1)i1=I;else i2=I;
 for(long k=0;k<N;k++){ double t=k*dt; 
  if(t<tcut1) i1+=dt*(pw(P,np,t)-v1-R1*i1)/L1; else i1=0; i2+=dt*(pw(U,nu,t)-v2-R2*i2)/L2; if(pw(U,nu,t)<=0.01&&i2<0)i2=0;
  double vs=sel==1?v1:v2,q=0; if(blk){if(vo-vs<.017)blk=0;} else if(vo-vs>.042)blk=1;
  if(on&&!blk){q=(vs-vo)/Ron; if(q>Imax)q=Imax;}
  double o1=sel==1?q:0,o2=sel==2?q:0,s1=(v1-w1)/.33,s2=(v2-w2)/1.; w1+=dt*s1/20e-6; w2+=dt*s2/5e-6;
  v1+=dt*(i1-o1-s1)/Cb; v2+=dt*(i2-o2-s2)/Cb; if(v1<0)v1=0; if(v2<0)v2=0; vo+=dt*(q-(vo>1?I:I*vo))/Co; if(vo<0)vo=0;
  int w; if(mode==0) w=v1>(sel==1?Vth:Vh)?1:2; else w=v1>v2+(sel==2?hys:-hys)?1:2;
  if(w!=sel&&on){sel=w;on=0;ts=t;n++;blk=0;} if(!on&&t-ts>=8e-6)on=1;
  if(vo<lo)lo=vo; if(vo>hi)hi=vo; if(ntr&&k%(N/ntr)==0&&k2<ntr){tr[4*k2]=t;tr[4*k2+1]=v1;tr[4*k2+2]=v2;tr[4*k2+3]=vo;k2++;} }
 o[0]=lo;o[1]=n;o[2]=vo;o[3]=hi; }
