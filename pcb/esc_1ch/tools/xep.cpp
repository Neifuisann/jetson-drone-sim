// Xếp chỗ linh kiện nhỏ bằng ủ nhiệt: tổng chiều dài dây + kéo tụ lại sát chân + phạt chồng nhau.
// Vào: stdin (xem xep.py). Ra: "chi phí" rồi x y góc của từng linh kiện.
#include <bits/stdc++.h>
using namespace std; typedef double D;
struct Pin{int net;D x[4],y[4];}; struct Part{D w[4][4];vector<Pin> p;D X,Y;int r;vector<int> nets;int rots;};
struct Near{int a,pa,b,pb;D w;}; struct Box{D a,b,c,d;};
int main(int c,char**v){ int seed=atoi(v[1]); long IT=atol(v[2]); mt19937 g(seed); auto U=[&]{return g()/4294967296.0;};
 D ax,ay,bx,by; cin>>ax>>ay>>bx>>by; int K;cin>>K; vector<Box> ko(K); for(auto&k:ko)cin>>k.a>>k.b>>k.c>>k.d;
 int NN;cin>>NN; vector<D> nw(NN); vector<vector<array<D,2>>> fx(NN); for(int i=0;i<NN;i++){int m;cin>>nw[i]>>m;while(m--){D x,y;cin>>x>>y;fx[i].push_back({x,y});}}
 int N;cin>>N; vector<Part> P(N); vector<vector<array<int,2>>> on(NN);
 for(int i=0;i<N;i++){auto&p=P[i]; for(int r=0;r<4;r++)for(int k=0;k<4;k++)cin>>p.w[r][k]; int m;cin>>m;p.p.resize(m); for(int j=0;j<m;j++){cin>>p.p[j].net;for(int r=0;r<4;r++)cin>>p.p[j].x[r]>>p.p[j].y[r]; if(p.p[j].net>=0){on[p.p[j].net].push_back({i,j}); if(find(p.nets.begin(),p.nets.end(),p.p[j].net)==p.nets.end())p.nets.push_back(p.p[j].net);}} p.X=ax+U()*(bx-ax);p.Y=ay+U()*(by-ay);p.r=g()%4;}
 int M;cin>>M; vector<Near> nr(M); vector<vector<int>> nb(N); for(int i=0;i<M;i++){auto&q=nr[i];cin>>q.a>>q.pa>>q.b>>q.pb>>q.w;nb[q.a].push_back(i);nb[q.b].push_back(i);}
 auto net=[&](int n){D a=1e9,b=-1e9,e=1e9,f=-1e9;for(auto&q:fx[n])a=min(a,q[0]),b=max(b,q[0]),e=min(e,q[1]),f=max(f,q[1]);for(auto&o:on[n]){auto&p=P[o[0]];D x=p.X+p.p[o[1]].x[p.r],y=p.Y+p.p[o[1]].y[p.r];a=min(a,x);b=max(b,x);e=min(e,y);f=max(f,y);}return b<a?0:nw[n]*(b-a+f-e);};
 auto nd=[&](int i){auto&q=nr[i];auto&a=P[q.a];auto&b=P[q.b];return q.w*hypot(a.X+a.p[q.pa].x[a.r]-b.X-b.p[q.pb].x[b.r],a.Y+a.p[q.pa].y[a.r]-b.Y-b.p[q.pb].y[b.r]);};
 auto ov=[](D a,D b,D c,D d,D e,D f,D g,D h){D x=min(c,g)-max(a,e),y=min(d,h)-max(b,f);return x>0&&y>0?min(x,y)*2+x*y:0.;};
 auto over=[&](int i){auto&p=P[i];D*w=p.w[p.r];D a=p.X+w[0],b=p.Y+w[1],cc=p.X+w[2],d=p.Y+w[3],s=0; s+=5*(max(0.,ax-a)+max(0.,ay-b)+max(0.,cc-bx)+max(0.,d-by)); for(auto&k:ko)s+=ov(a,b,cc,d,k.a,k.b,k.c,k.d); for(int j=0;j<N;j++)if(j!=i){auto&q=P[j];D*z=q.w[q.r];s+=ov(a,b,cc,d,q.X+z[0],q.Y+z[1],q.X+z[2],q.Y+z[3]);}return s;};
 auto loc=[&](int i,D L){D s=L*over(i);for(int n:P[i].nets)s+=net(n);for(int k:nb[i])s+=nd(k);return s;};
 D T0=12,T1=.02;
 for(long it=0;it<IT;it++){D f=(D)it/IT,T=T0*pow(T1/T0,f),L=3+60*f*f,R=max(.15,14*pow(1-f,1.5)); int i=g()%N; 
  if(U()<.18&&N>1){int j=g()%N;if(j==i)continue;D a=loc(i,L)+loc(j,L);swap(P[i].X,P[j].X);swap(P[i].Y,P[j].Y);D b=loc(i,L)+loc(j,L);if(b>a&&U()>=exp((a-b)/T)){swap(P[i].X,P[j].X);swap(P[i].Y,P[j].Y);}continue;}
  auto&p=P[i];D x=p.X,y=p.Y;int r=p.r;D a=loc(i,L); if(U()<.25)p.r=g()%4; else {p.X=round((x+(U()*2-1)*R)*20)/20;p.Y=round((y+(U()*2-1)*R)*20)/20;} D b=loc(i,L); if(b>a&&U()>=exp((a-b)/T)){p.X=x;p.Y=y;p.r=r;}}
 D s=0,o=0;for(int n=0;n<NN;n++)s+=net(n);for(int k=0;k<M;k++)s+=nd(k);for(int i=0;i<N;i++)o+=over(i); printf("%.2f %.3f\n",s+40*o,o);for(auto&p:P)printf("%.3f %.3f %d\n",p.X,p.Y,p.r*90);
}
