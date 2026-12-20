#include "nemo_b2_scheduler.hpp"
#include "nemo_b7_limits.hpp"
#include <barrier>
#include <cassert>
#include <future>
#include <iostream>
using S=xe2::NemoB2Scheduler;
int main(){for(auto [name,n,w]:b7::profiles){
 std::barrier start(n);int seen[4]={},end[4]={};int widest=0;
 S s(100,w,{},0,128,[&](auto& ids,auto& pos,auto& in,auto&,auto& out,auto& drafted,auto& accepted){
  drafted.assign(ids.size(),0); accepted.assign(ids.size(),0);
  widest=std::max(widest,int(ids.size()));
  for(size_t j=0;j<ids.size();++j){int id=ids[j];assert(id>=0&&id<n);if(!seen[id])seen[id]=in[j][0];
   assert(pos[j]==end[id]);end[id]+=in[j].size();assert(end[id]<=w);
   for(int t:in[j])assert(t==seen[id]);out[j]={seen[id]};}
 },n,0);
 std::vector<std::future<void>> jobs;
 for(int i=1;i<=n;++i)jobs.push_back(std::async(std::launch::async,[&,i]{GenerateRequest r;r.prompt_ids.assign(w-512,i);r.max_tokens=512;r.on_start=[&]{start.arrive_and_wait();};int got=0;
 auto a=s.submit(r,[&](int t,auto*){assert(t==i);++got;return true;});assert(a.prefill_tokens==w-512&&got==512);}));
 for(auto& j:jobs)j.get();for(int i=0;i<n;++i)assert(end[i]==w-1);
 GenerateRequest r;r.prompt_ids.assign(w,1);r.max_tokens=1;bool refused=false;try{s.submit(r,[](int,auto*){return true;});}catch(const std::invalid_argument&){refused=true;}assert(refused);
 std::cout<<name<<" scheduler only width="<<widest<<" each input="<<w-512<<" output=512 overflow rejected\n";
}}
