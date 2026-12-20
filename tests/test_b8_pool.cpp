#include "nemo_b2_scheduler.hpp"
#include <cassert>
#include <barrier>
#include <future>
#include <iostream>
using S=xe2::NemoB2Scheduler;
int main(){
 int expected[4]={};bool small=false;int width=0;
 S s(100,131072,{},1,128,[&](auto& ids,auto& pos,auto& input,auto& depths,auto& out,auto& d,auto& a){
  unsigned used=0; width=std::max(width,int(ids.size()));
  for(int r=0;r<int(ids.size());r++){
   int i=ids[r];assert(!pos[r]||pos[r]==expected[i]);expected[i]=pos[r]+input[r].size()+depths[r];
   bool wide=expected[i]>65536;assert(!wide || !(i&1));unsigned mask=(wide?3:1)<<i;assert(!(used&mask));used|=mask;
   if(input[r].size()==64)small=true;
   d[r]=a[r]=depths[r];out[r].assign(1+a[r],input[r].back());
  }
 },4,2,true);
 auto go=[&](GenerateRequest q){return s.submit(q,[&](int t,auto*){assert(t==q.prompt_ids.back());return true;});};
 for(int n:{4,2,4}){
  std::barrier gate(n);std::vector<std::future<GenerateStats>> f;int w=262144/n;width=0;
  for(int i=0;i<n;i++){GenerateRequest r;r.prompt_ids.assign(w-512,10+i);r.max_tokens=512;r.b8_session=std::to_string(i);r.on_start=[&]{gate.arrive_and_wait();};f.push_back(std::async(std::launch::async,go,r));}
  for(auto& x:f){auto t=x.get();assert(t.completion_tokens==512&&t.cached_tokens+t.prefill_tokens==w-512);}
  assert(width==n);std::cout<<n<<" concurrent slots x "<<w<<" OK\n";
 }
 GenerateRequest r;r.b8_session="one";r.prompt_ids.assign(200,8);r.max_tokens=5;
 assert(go(r).spec_accepted>0);r.prompt_ids.resize(209,8);assert(go(r).cached_tokens==204);
 r.prompt_ids.resize(220,8);s.submit(r,[](int,auto*){return false;});r.prompt_ids.resize(260,8);assert(go(r).cached_tokens==0);
 // Recording callback held during decode; a new prompt should be chunked smaller.
 std::promise<void> entered,leave;auto gate=leave.get_future().share();small=false;
 auto live=std::async(std::launch::async,[&]{int count=0;return s.submit(r,[&](int,auto*){if(++count==2){entered.set_value();gate.wait();}return true;});});
 entered.get_future().wait();GenerateRequest q;q.prompt_ids.assign(1000,7);q.max_tokens=3;go(q);leave.set_value();live.get();assert(small);
 auto m=s.metrics();assert(m.policy_switches>=2&&m.cancelled==1&&m.failures==0);std::cout<<"rollback accounting, cancel eviction, short chunks and policy OK\n";
}
