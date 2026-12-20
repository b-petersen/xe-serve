#include "nemo_b7_limits.hpp"
#include <cassert>
#include <iostream>
using namespace b7;
int main(){
 for(auto [a,n,w]: {Profile{"4x32k",4,32768},Profile{"4x64k",4,65536},Profile{"2x128k",2,131072}}){
  assert(allowed(a,n,w,true,0,128,false));assert(allowed(a,n,w,true,1,128,false));
  assert(!allowed(a,n,w+1,true,0,128,false)); assert(!allowed(a,n,w-1,true,0,128,false));
  assert(!allowed(a,6-n,w,true,0,128,false));assert(!allowed(a,n,w,false,0,128,false));
  assert(!allowed(a,n,w,true,2,128,false));assert(!allowed(a,n,w,true,1,512,false));assert(!allowed(a,n,w,true,1,128,true));
  assert(!allowed("bad",n,w,true,0,128,false)); assert(!allowed("",n,w,true,0,128,false));
  std::cout<<a<<" total "<<n*w<<" OK\n";
 }
}
