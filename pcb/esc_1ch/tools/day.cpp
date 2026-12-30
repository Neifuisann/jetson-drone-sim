// Đi dây 3 lớp (0=F 1=B 2=In2) trên lưới 0,05 mm, gỡ và đi lại khi đụng nhau. In1 là GND liền, không đi dây.
// stdin: xem day.py. stdout: T job lớp x1 y1 x2 y2 rộng | V job x y | F job (không đi được)
#include <bits/stdc++.h>
using namespace std; typedef float D; const int S=20; const D CL=.137f,VR=.25f;
int X,Y,N; struct It{int job,net,lay;D x,y,u,v,r;int k;}; // k 0 pad 1 dây 2 via
D ds(const It&o,D a,D b){D c,d;if(o.k==0){c=max({0.f,o.x-a,a-o.u});d=max({0.f,o.y-b,b-o.v});}else{D dx=o.u-o.x,dy=o.v-o.y;a-=o.x;b-=o.y;D t=(a*dx+b*dy)/(dx*dx+dy*dy+1e-12f);t=min(1.f,max(0.f,t));c=a-t*dx;d=b-t*dy;}return sqrt(c*c+d*d)-o.r;}
struct Job{int net;D w,wmin;int plane;vector<array<int,2>> tg;array<D,3> lc;int fails=0;}; struct Rg{int net;D a,b,c,d;}; struct Ko{int lay,cls;D a,b,c,d;};
vector<It> fix,rt; vector<Job> J; vector<Rg> rg; vector<Ko> ko; vector<D> dist,soft,vsoft,hist; vector<int> pv; vector<char> hard,vh,ok,goal,done; vector<int> cls;
template<class Fn> void each(const It&o,D m,Fn f){D R=m+max(o.r,0.f);int a=max(0,(int)ceil((min(o.x,o.u)-R)*S)),b=min(X-1,(int)((max(o.x,o.u)+R)*S)),c=max(0,(int)ceil((min(o.y,o.v)-R)*S)),d=min(Y-1,(int)((max(o.y,o.v)+R)*S));for(int i=a;i<=b;i++)for(int j=c;j<=d;j++){D q=ds(o,i/(D)S,j/(D)S);if(q<m)f(i*Y+j,q);}}
bool route(int id,D pen){ Job&j=J[id]; D W=j.w; vector<It> own; 
 fill(hard.begin(),hard.end(),0);fill(soft.begin(),soft.end(),0);fill(vh.begin(),vh.end(),0);fill(vsoft.begin(),vsoft.end(),0);
 for(auto&k:ko)if(k.cls==cls[j.net]||k.cls<0)for(int i=max(0,(int)ceil(k.a*S));i<=min(X-1,(int)(k.c*S));i++)for(int q=max(0,(int)ceil(k.b*S));q<=min(Y-1,(int)(k.d*S));q++){if(k.lay<3)hard[k.lay*N+i*Y+q]=1;else vh[i*Y+q]=1;}
 auto put=[&](const It&o,bool s){ if(o.net==j.net){ if(o.k==2)each(o,.31,[&](int c,D){vh[c]|=2;}); if(o.k==0&&(o.u-o.x)*(o.v-o.y)<4)each(o,.2,[&](int c,D){vh[c]|=1;}); return;}
  D m=CL+W/2; for(int l=0;l<3;l++)if(o.lay>>l&1)each(o,m,[&](int c,D){if(s)soft[l*N+c]+=pen;else hard[l*N+c]=1;}); each(o,CL+VR,[&](int c,D){if(s)vsoft[c]+=pen;else vh[c]|=1;}); if(o.k==2)each(o,.31,[&](int c,D){if(s)vsoft[c]+=pen;else vh[c]|=1;});};
 for(auto&o:fix)put(o,false); for(auto&o:rt)if(o.job!=id)put(o,true);
 int e=ceil((.3+W/2)*S),ev=ceil((.3+VR)*S); for(int i=0;i<X;i++)for(int q=0;q<Y;q++){int m=min({i,q,X-1-i,Y-1-q});if(m<e)for(int l=0;l<3;l++)hard[l*N+i*Y+q]=1;if(m<ev)vh[i*Y+q]=1;}
 // cây: bắt đầu từ đích 0, nối lần lượt đích gần nhất
 int T=j.tg.size(); vector<char> in(T,0); in[0]=1; vector<It> tree; auto cells=[&](It o,auto f){if(o.k==0){D a=min(.1f,.35f*(o.u-o.x)),b=min(.1f,.35f*(o.v-o.y));o.x+=a;o.u-=a;o.y+=b;o.v-=b;}for(int l=0;l<3;l++)if(o.lay>>l&1)each(o,1e-4,[&](int c,D){f(l*N+c);});}; for(int k:j.tg[0])if(k>=0)tree.push_back(fix[k]);
 int left=j.plane?1:T-1; while(left--){
  fill(goal.begin(),goal.end(),0);fill(done.begin(),done.end(),0);fill(dist.begin(),dist.end(),1e9f); D bx=1e9,by=1e9,cx=-1e9,cy=-1e9;
  if(!j.plane)for(int t=0;t<T;t++)if(!in[t])for(int k:j.tg[t])if(k>=0){cells(fix[k],[&](int c){goal[c]=t+1;});bx=min(bx,fix[k].x);by=min(by,fix[k].y);cx=max(cx,fix[k].u);cy=max(cy,fix[k].v);}
  auto H=[&](int c){if(j.plane)return 0.f;D x=(c%N/Y)/(D)S,y=(c%Y)/(D)S;D a=max({0.f,bx-x,x-cx}),b=max({0.f,by-y,y-cy});return (max(a,b)+.414f*min(a,b))*S;};
  priority_queue<pair<D,int>,vector<pair<D,int>>,greater<>> q; vector<char> isv; for(auto&o:tree)cells(o,[&](int c){if(dist[c]>0){dist[c]=0;pv[c]=-1;q.push({H(c),c});}});
  int end=-1; bool pe=false; while(!q.empty()){auto [f,c]=q.top();q.pop();if(done[c])continue;done[c]=1;int l=c/N,p=c%N,x=p/Y,y=p%Y; if(goal[c]){end=c;break;}
   if(j.plane==1&&0){} if(c>=0&&j.plane&&dist[c]>=0&&!vh[p]){bool g=false;D a=x/(D)S,b=y/(D)S;for(auto&r:rg)if(r.net==j.net&&a>=r.a&&a<=r.c&&b>=r.b&&b<=r.d)g=true; if(g&&vsoft[p]<=pen*3){ // via thành đích: tính như một bước
      if(vsoft[p]==0||dist[c]>60){end=c;pe=true;break;}}}
   int dl=pv[c]>=0?c-pv[c]:0; static const int dx[]={0,0,1,-1,1,-1,1,-1},dy[]={1,-1,0,0,1,1,-1,-1};
   auto add=[&](int n,D co){D g=dist[c]+co;if(!done[n]&&g<dist[n]-1e-3f){dist[n]=g;pv[n]=c;q.push({g+H(n),n});}};
   for(int k=0;k<8;k++){int u=x+dx[k],v=y+dy[k];if(u<0||v<0||u>=X||v>=Y)continue;int n=l*N+u*Y+v;if(hard[n]&&!goal[n])continue;add(n,(k<4?1.f:1.414f)*j.lc[l]*(1+soft[n]+hist[n])+(dl&&dl!=n-c?1.5f:0));}
   if(!vh[p])for(int m=0;m<3;m++)if(m!=l&&!hard[m*N+p]&&j.lc[m]<50)add(m*N+p,24+20*(vsoft[p]+hist[p])); }
  if(end<0){ return false;}
  vector<int> P;for(int c=end;c>=0;c=pv[c])P.push_back(c); if(pe){D x=(end%N/Y)/(D)S,y=(end%Y)/(D)S;own.push_back({id,j.net,7,x,y,x,y,VR,2});tree.push_back(own.back());}
  size_t a=0; for(size_t i=1;i<P.size();i++){ if(P[i]/N!=P[i-1]/N){D x=(P[i]%N/Y)/(D)S,y=(P[i]%Y)/(D)S;own.push_back({id,j.net,7,x,y,x,y,VR,2});tree.push_back(own.back());a=i;continue;} if(i+1==P.size()||P[i+1]-P[i]!=P[i]-P[i-1]){It o{id,j.net,1<<(P[i]/N),(P[a]%N/Y)/(D)S,(P[a]%Y)/(D)S,(P[i]%N/Y)/(D)S,(P[i]%Y)/(D)S,W/2,1};own.push_back(o);tree.push_back(o);a=i;} }
  if(!j.plane){int t=goal[end]-1;in[t]=1;for(int k:j.tg[t])if(k>=0)tree.push_back(fix[k]);}
 }
 for(auto it=rt.begin();it!=rt.end();)if(it->job==id)it=rt.erase(it);else ++it; for(auto&o:own)rt.push_back(o); return true;}
int main(int c,char**v){int seed=atoi(v[1]);double TL=atof(v[2]);mt19937 g(seed); D bw,bh;cin>>bw>>bh;X=lround(bw*S)+1;Y=lround(bh*S)+1;N=X*Y; dist.resize(3*N);soft.resize(3*N);hist.assign(3*N,0);vsoft.resize(N);pv.resize(3*N);hard.resize(3*N);vh.resize(N);goal.resize(3*N);done.resize(3*N);
 int n;cin>>n;cls.resize(n);for(int&q:cls)cin>>q; cin>>n;fix.resize(n);for(auto&o:fix){cin>>o.net>>o.lay>>o.x>>o.y>>o.u>>o.v>>o.r>>o.k;o.job=-1;} cin>>n;ko.resize(n);for(auto&o:ko)cin>>o.lay>>o.cls>>o.a>>o.b>>o.c>>o.d; cin>>n;rg.resize(n);for(auto&o:rg)cin>>o.net>>o.a>>o.b>>o.c>>o.d;
 cin>>n;J.resize(n);for(auto&j:J){int m;cin>>j.net>>j.w>>j.plane>>j.lc[0]>>j.lc[1]>>j.lc[2]>>m;while(m--){int a;cin>>a;j.tg.push_back({a,-1});}}
 vector<int> q(n);iota(q.begin(),q.end(),0); vector<D> key(n);for(int i=0;i<n;i++){key[i]=J[i].plane*50+J[i].tg.size()*3+(g()%1000)/(seed?120.:1e9);} stable_sort(q.begin(),q.end(),[&](int a,int b){return key[a]<key[b];}); deque<int> Q(q.begin(),q.end()); D pen=2;int it=0; auto t0=chrono::steady_clock::now(); set<int> bad;
 while(!Q.empty()&&chrono::duration<double>(chrono::steady_clock::now()-t0).count()<TL){int id=Q.front();Q.pop_front();it++;pen=min(60.,2+it*.12); if(!route(id,pen)){if(++J[id].fails<3)Q.push_back(id);else bad.insert(id);continue;}
  set<int> hit; for(auto&a:rt)if(a.job==id)for(auto&b:rt)if(b.net!=J[id].net&&!hit.count(b.job)&&((a.lay&b.lay)||(a.k==2&&b.k==2))){D m=a.r+CL-.012; if(a.k==2||b.k==2)m=max(m,0.f); D L=hypot(a.u-a.x,a.v-a.y);int st=max(1,(int)(L/.05));for(int i=0;i<=st;i++){D x=a.x+(a.u-a.x)*i/st,y=a.y+(a.v-a.y)*i/st;if(ds(b,x,y)<m){hit.insert(b.job);int cc=lround(x*S)*Y+lround(y*S);for(int l=0;l<3;l++)if(a.lay>>l&1)hist[l*N+cc]+=.6;break;}}}
  else if(b.net==J[id].net&&b.job!=id&&a.k==2&&b.k==2&&hypot(a.x-b.x,a.y-b.y)<.54&&hypot(a.x-b.x,a.y-b.y)>.01)hit.insert(b.job);
  for(int h:hit){for(auto k=rt.begin();k!=rt.end();)if(k->job==h)k=rt.erase(k);else ++k;Q.push_back(h);} }
 if(Q.empty()&&bad.empty()){fill(hist.begin(),hist.end(),0);vector<int> o(n);iota(o.begin(),o.end(),0);for(int r=0;r<3;r++){shuffle(o.begin(),o.end(),g);for(int i:o)if(!(J[i].plane))route(i,4000);}}
 fprintf(stderr,"seed %d: %d lượt, còn %zu, kẹt %zu\n",seed,it,Q.size(),bad.size()); for(int b:bad)printf("F %d\n",b);for(int b:Q)printf("F %d\n",b); for(auto&o:rt)if(o.k==2)printf("V %d %.3f %.3f\n",o.job,o.x,o.y);else printf("T %d %d %.3f %.3f %.3f %.3f %.3f\n",o.job,o.lay==1?0:o.lay==2?1:2,o.x,o.y,o.u,o.v,o.r*2);}
