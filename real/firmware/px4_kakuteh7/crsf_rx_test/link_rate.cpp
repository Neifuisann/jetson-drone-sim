#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>
#include <random>
#include <cmath>
#include <stdint.h>
#include "crsf.h"
#include "common_rc.h"
typedef std::vector<uint8_t> B;
int main(int c,char**a){
 std::mt19937 g(3); uint16_t v[18],n;
 for(int cap: {37,300}) for(int hz: {150,250,333,500}){
  std::deque<uint8_t> q; double T=60; double byte=10.0/420000; long rx=0,pub=0,wrong=0,drop=0; double next=0,line=0; double ls=0; double tr=0; double maxgap=0,lastp=0; std::vector<double> arr; std::vector<uint8_t> by;
  uint8_t p[22]; uint16_t want[16]; 
  // sticks drift slowly, switches at rest: new content each 0.5 s, truth list kept to check decodes
  std::vector<std::vector<uint16_t>> truth; 
  double content=0; long fr=0; size_t bi=0; std::vector<std::pair<double,int>> dummy;
  for(auto&x:p)x=g()&255;
  std::vector<std::vector<uint8_t>> frames;
  auto conv=[&](const uint8_t*pp){std::vector<uint16_t> r; for(int k=0;k<16;k++){unsigned x=0; for(int b=0;b<11;b++){int i=11*k+b; x|=((pp[i/8]>>(i%8))&1)<<b;} const float s=(2012.f-988.f)/(1811.f-172.f), o=988.f-172.f*s; r.push_back((uint16_t)(s*x+o));} return r;};
  for(double t=0;t<T;t+=1.0/hz){ if(t-content>0.5){content=t; for(auto&x:p)x=g()&255;} 
    B f{0xC8,24,0x16}; f.insert(f.end(),p,p+22); f.push_back(crc8_dvb_s2_buf(&f[2],23)); truth.push_back(conv(p));
    if(t-ls>=0.1){ls=t; B l{0xC8,12,0x14,1,2,3,4,5,6,7,8,9,10}; l.push_back(crc8_dvb_s2_buf(&l[2],11)); f.insert(f.end(),l.begin(),l.end());}
    double s=std::max(line,t); for(auto b:f){s+=byte; arr.push_back(s); by.push_back(b);} line=s; }
  static uint8_t buf[400];
  for(double t=0;t<T;t+=0.004){ while(bi<by.size()&&arr[bi]<=t){ if(q.size()<599) q.push_back(by[bi]); else drop++; bi++; }
    int m=std::min<int>(cap,q.size()); for(int i=0;i<m;i++){buf[i]=q.front();q.pop_front();} rx+=m;
    if(m&&crsf_parse(0,buf,m,v,&n,16)){ pub++; maxgap=std::max(maxgap,t-lastp); lastp=t; bool ok=false; long c0=(long)(t*hz); for(long k=std::max(0L,c0-(long)(hz*1.3)); k<=c0+1&&k<(long)truth.size();k++) if(!memcmp(truth[k].data(),v,32)){ok=true;break;} if(!ok)wrong++; }
  }
  printf("read max %3d B, link %3d Hz: rx %5.0f B/s, dropped %4.1f %%, published %5.1f Hz, wrong %.3f %%, longest gap %3.0f ms, queue %zu B\n",cap,hz,rx/T,100.0*drop/by.size(),pub/T,100.0*wrong/std::max(1L,pub),maxgap*1e3,q.size());
 }}
