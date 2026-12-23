#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <stdint.h>
#include "crsf.h"
#include "common_rc.h"
typedef std::vector<uint8_t> B;
static B rcf(const uint8_t *p){B f{0xC8,24,0x16};f.insert(f.end(),p,p+22);f.push_back(crc8_dvb_s2_buf(&f[2],23));return f;}
int main(){
 uint16_t v[18],n; std::mt19937 g(1);
 // run 2's steady frame, one LSB pattern whose join passes the CRC, and the join itself
 long bad=0,good=0,total=0,joins=0,passes=0;
 for(int c=0;c<200000;c++){
  uint8_t p[22]; for(auto&x:p)x=g()&255; B a=rcf(p); B s;
  // good good [cut a at 9 + k] good good, content at rest
  int cut=3+g()%22; auto add=[&](const B&f){s.insert(s.end(),f.begin(),f.end());};
  add(a);add(a); s.insert(s.end(),a.begin(),a.begin()+cut); add(a);add(a);add(a);
  uint16_t want[16]; bool have=false; joins++;
  // fresh decode as reference
  size_t i=0; bool wrong=false;int ok=0;
  while(i<s.size()){ size_t l=1+g()%40; if(l>s.size()-i)l=s.size()-i;
    for(size_t k=0;k<l;k++){ if(crsf_parse(0,&s[i+k],1,v,&n,16)){ if(!have){memcpy(want,v,32);have=true;} else if(memcmp(want,v,32)) wrong=true; ok++; } } i+=l; }
  total+=6; good+=ok; if(wrong)bad++;
 }
 printf("joins %ld, wrong channel sets passed on %ld (1 in %.0f), frames decoded %ld\n",joins,bad,bad?(double)joins/bad:0.0,good);
 // a real frame that holds the header by chance must still get through when repeated
 uint8_t p[22]={0xe0,3,0x9f,0xf7,0xc0,0xe7,0xC8,0x18,0x16,1,2,3,4,5,6,7,8,9,10,11,12,13}; B a=rcf(p); int ok=0; for(int k=0;k<10;k++) for(auto b:a) ok+=crsf_parse(0,&b,1,v,&n,16);
 printf("real frame with the header inside, 10 sent: %d decoded\n",ok);
}
