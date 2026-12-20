#include "nemo_b2_scheduler.hpp"
#include <cassert>
#include <future>
#include <iostream>
using S=xe2::NemoB2Scheduler;
int main(){
 int pos[4]={};int biggest=0;
 S s(100,131072,{},1,128,[&](auto& ids,auto& at,auto& in,auto& depth,auto& out,auto& d,auto& a){
 for(int r=0;r<int(ids.size());r++){int i=ids[r];assert(at[r]==0||at[r]==pos[i]);pos[i]=at[r]+in[r].size();biggest=std::max(biggest,int(in[r].size()));d[r]=depth[r];a[r]=0;out[r]={42};}
 },4,2,true);
 GenerateRequest req;req.max_tokens=3;req.prompt_ids.assign(2048,2);req.b8_session="alpha";
 auto go=[&](GenerateRequest r){return s.submit(r,[](int,auto*){return true;});};
 assert(go(req).cached_tokens==0);assert(biggest==256);
 req.prompt_ids.insert(req.prompt_ids.end(),{42,42,42,3});assert(go(req).cached_tokens==2050);
 req.prompt_ids.insert(req.prompt_ids.end(),{42,42,42,4});req.b8_session="beta";assert(go(req).cached_tokens==0);
 req.b8_session="alpha";req.prompt_ids[0]=9;assert(go(req).cached_tokens==0);
 req.prompt_ids.assign(131071,2);bool rejected=false;try{go(req);}catch(std::invalid_argument&){rejected=true;}assert(rejected);
 std::promise<void> started,done;auto wait=done.get_future().share();req.prompt_ids.resize(65536);req.on_start=[&]{started.set_value();wait.wait();};auto fut=std::async(std::launch::async,go,req);started.get_future().wait();
 req.on_start={};req.b8_session="gamma";assert(go(req).completion_tokens==3);done.set_value();fut.get();
 std::cout<<"cache, tenant, edits, chunk, reserve, two wide slots OK\n";
}
