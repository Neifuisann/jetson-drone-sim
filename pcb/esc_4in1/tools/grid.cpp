// Local octilinear A* for the two outer layers and one internal signal layer.
// Coordinates in mm, independent of KiCad layer IDs. Vias are plated through.
#include <algorithm>
#include <vector>
#include <queue>
#include <cmath>
using namespace std;
struct Obstacle {
    int net, layers;
    double x,y,u,v,r;
    int type; // rectangle, capsule, via, no-routing region
    double distance(double a, double b) const {
        if (type==0 || type==3) {
            a=max({0.,x-a,a-u}); b=max({0.,y-b,b-v});
        } else {
            double dx=u-x,dy=v-y;
            a-=x;b-=y;
            double t=clamp((a*dx+b*dy)/(dx*dx+dy*dy+1e-15),0.,1.);
            a-=t*dx;b-=t*dy;
        }
        return sqrt(a*a+b*b)-r;
    }
};
static vector<Obstacle> obs;
extern "C" void shape(int n,int l,double x,double y,double u,double v,double r,int kind){
    obs.push_back({n,l,x,y,u,v,r,kind});
}
extern "C" int viacheck(int n,double x,double y,double radius,int mask){
    if(min({x,y,77-x,55-y})<radius+.35)return 0;
    for(auto &o:obs){
        if(!(o.layers&mask) || o.type==3 || (o.net==n && o.type!=2))continue;
        if(o.distance(x,y)<radius+(o.net==n?.055:.135))return 0;
    }
    return 1;
}
struct Step {
    int i; float cost,est;
    bool operator<(const Step &o) const {return est>o.est;}
};
constexpr int scale=20;
constexpr int X=77*scale+1,Y=55*scale+1,N=X*Y;
static float dista[4*N];
static int prevStep[4*N],block[4*N],viaBlock[N],seen[4*N],done[4*N],target[4*N],pad[N],viaHere[N],run;
static int xy(int x,int y){return x*Y+y;}
static int point(double x,double y,int z){return xy(lround(x*scale),lround(y*scale))+z*N;}
extern "C" int route(int net,double ax,double ay,int az,double bx,double by,int bz,double w,double margin,
                     int layers,int mask,double *out){
    // bz=-1 asks for an escape to a plane. bz=-2 accepts any existing via.
    ++run;
    int x0=max(10,int((min(ax,bx)-margin)*scale)),x1=min(X-11,int((max(ax,bx)+margin)*scale));
    int y0=max(10,int((min(ay,by)-margin)*scale)),y1=min(Y-11,int((max(ay,by)+margin)*scale));
    const double tr=.137+w*.5,via=.34,halo=max(tr,via);
    for(auto &o:obs){
        if(!(o.layers&mask) || (o.net==net && o.type!=2 && o.type!=0))continue;
        double b=halo+o.r;
        int xmin=max(x0,int((min(o.x,o.u)-b)*scale)),xmax=min(x1,int((max(o.x,o.u)+b)*scale+1));
        int ymin=max(y0,int((min(o.y,o.v)-b)*scale)),ymax=min(y1,int((max(o.y,o.v)+b)*scale+1));
        if(xmin>xmax || ymin>ymax) continue;
        for(int i=xmin;i<=xmax;++i)for(int j=ymin;j<=ymax;++j){
            int k=xy(i,j);
            double d=o.distance(i/double(scale),j/double(scale));
            if(o.net==net){
                if(o.type==2){
                    if(d<.26)viaBlock[k]=run;
                    if(d<=-.12 && (o.layers&mask)==mask)viaHere[k]=run;
                }
                if(o.type==0 && d<.25)pad[k]=run;
                continue;
            }
            if(d<via && o.type!=3)viaBlock[k]=run;
            if(d<tr)for(int z=0;z<4;++z)if(o.layers&(1<<z))block[k+N*z]=run;
        }
    }
    int start=point(ax,ay,az),goal=point(bx,by,max(bz,0));
    if(block[start]==run || (bz>=0 && block[goal]==run))return 0;
    int dx[]={0,0,1,-1,1,-1,1,-1},dy[]={1,-1,0,0,1,1,-1,-1};
    priority_queue<Step> q;
    q.push({start,0,0});dista[start]=0;seen[start]=run;prevStep[start]=-1;
    while(!q.empty()){
        auto s=q.top();q.pop();int a=s.i;
        if(done[a]==run)continue;
        done[a]=run;
        int t=a%N,x=t/Y,y=t%Y,z=a/N;
        bool ok=viaHere[t]==run;
        bool can=viaBlock[t]!=run && min({x,y,X-1-x,Y-1-y})>=12;
        if((bz>=0 && a==goal)||(bz<0 && (ok || (bz==-1 && can && (pad[t]!=run || a==start))))){
            int count=0;
            if(bz<0 && !ok){out[0]=x/double(scale);out[1]=y/double(scale);out[2]=-1;count++;}
            int last=-10000000;
            for(int b=a;b>=0;b=prevStep[b]){
                int delta=b-prevStep[b];
                if(delta==last && prevStep[b]>=0)continue;
                out[count*3]=(b%N/Y)/double(scale);
                out[count*3+1]=(b%Y)/double(scale);
                out[count*3+2]=b/N;
                last=delta;count++;
                if(count>4090)return 0;
            }
            return count;
        }
        auto add=[&](int next,float cost){
            if(block[next]==run || done[next]==run)return;
            float g=s.cost+cost;
            if(seen[next]==run && g>=dista[next]-.001)return;
            prevStep[next]=a;dista[next]=g;seen[next]=run;
            int i=abs(next%N/Y-goal%N/Y),j=abs(next%Y-goal%Y);
            float h=bz<0 ? 0 : max(i,j)+.4142f*min(i,j)+(next/N!=bz?12:0);
            q.push({next,g,g+h});
        };
        for(int k=0;k<8;++k){
            int u=x+dx[k],v=y+dy[k];
            if(u<x0 || u>x1 || v<y0 || v>y1)continue;
            if(min({u,v,X-1-u,Y-1-v})/double(scale)<.32+w/2)continue;
            int next=xy(u,v)+z*N;
            bool bend=prevStep[a]>=0 && next-a!=a-prevStep[a];
            add(next,(k>=4?1.4142f:1.f)+(bend?2.4f:0.f));
        }
        if((can||ok)&&bz>=0)for(int j=0;j<4;++j)
            if(j!=z && (layers&(1<<j))) add(t+j*N,ok ? 1.f : (pad[t]==run ? 44.f : 32.f));
    }
    return 0;
}
