#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct{float f,g;int s;signed char d;}N;
static N*h;static int n,cap;
static void push(N x){if(n==cap){cap=cap?cap*2:65536;h=realloc(h,cap*sizeof(N));}int i=n++;while(i){int p=(i-1)/2;if(h[p].f<=x.f)break;h[i]=h[p];i=p;}h[i]=x;}
static N pop(){N r=h[0],x=h[--n];int i=0;for(;;){int c=2*i+1;if(c>=n)break;if(c+1<n&&h[c+1].f<h[c].f)c++;if(h[c].f>=x.f)break;h[i]=h[c];i=c;}h[i]=x;return r;}
int astar(int NX,int NY,const unsigned char*B,const unsigned char*VB,const float*P,const float*PV,const int*st,int ns,const unsigned char*G,const float*H,float viac,float maxc,int*out){
 int M=NX*NY,i;float*D=malloc(2*M*sizeof(float));int*pr=malloc(2*M*sizeof(int));unsigned char*C=calloc(2*M,1);
 for(i=0;i<2*M;i++)D[i]=1e9f,pr[i]=-1; n=0;
 static const int dx[8]={1,-1,0,0,1,1,-1,-1},dy[8]={0,0,1,-1,1,-1,1,-1};
 for(i=0;i<ns;i++){D[st[i]]=0;push((N){H[st[i]%M],0,st[i],-1});}
 int L=0;
 while(n){N q=pop();int s=q.s;if(C[s])continue;C[s]=1;if(q.g>maxc)break;
  if(G[s]){while(s>=0){out[L++]=s;s=pr[s];}break;}
  int c0=s%M,x=c0/NY,y=c0%NY,k;
  for(k=0;k<8;k++){int a=x+dx[k],b=y+dy[k];if(a<0||b<0||a>=NX||b>=NY)continue;int t=s+dx[k]*NY+dy[k];if(B[t]||C[t])continue;
   float g=q.g+(k<4?1.f:1.4142f)+P[t]+((q.d>=0&&q.d!=k)?.6f:0);if(g<D[t]-1e-6f){D[t]=g;pr[t]=s;push((N){g+H[t%M],g,t,k});}}
  if(!VB[c0]){int t=s<M?s+M:s-M;if(!B[t]&&!C[t]){float g=q.g+viac+PV[c0]+P[t];if(g<D[t]-1e-6f){D[t]=g;pr[t]=s;push((N){g+H[c0],g,t,-1});}}}
 }
 free(D);free(pr);free(C);return L;}
