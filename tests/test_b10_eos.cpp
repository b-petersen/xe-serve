#include "nemo_b2_scheduler.hpp"
#include <cassert>
#include <iostream>
using S=xe2::NemoB2Scheduler;
int main(){
 for(int mode=0;mode<5;++mode){
  int expected[4]={};
  S s(100,131072,{9},1,128,[&](auto& ids,auto& pos,auto& in,auto& depths,auto& out,auto& d,auto& a){
   for(size_t r=0;r<ids.size();++r){
    int i=ids[r];assert(!pos[r]||pos[r]==expected[i]);d[r]=a[r]=depths[r];
    expected[i]=pos[r]+in[r].size()+a[r];out[r]={7};
    if(a[r])out[r]=mode==4?S::V{8,9}:S::V{9,6};
   }
  },4,2,true);
  GenerateRequest q;q.b8_session="A";q.prompt_ids.assign(100,5);q.stop_on_eos=true;q.max_tokens=5;
  auto cb=[](int t,auto*){assert(t!=6&&t!=9);return true;};
  auto first=s.submit(q,cb);assert(first.spec_accepted==1);
  q.prompt_ids.push_back(7);if(mode==4)q.prompt_ids.push_back(8);q.prompt_ids.push_back(mode==1?3:9);q.prompt_ids.push_back(4);
  if(mode==2)q.b8_session="B";if(mode==3)q.prompt_ids[10]=2;
  auto second=s.submit(q,cb);assert(second.cached_tokens==((mode==0||mode==4)?102:0));
 }
 std::cout<<"accepted EOS, bonus EOS, edited EOS, foreign session and changed prompt OK\n";
}
