#include "nemochonk_model.hpp"
#include <cassert>
int main(){using namespace xe2::detail;
 for(int mask=0;mask<16;mask++){
 std::vector<NcB2Segment> s;int n=0;
 for(int i=0;i<4;i++){int k=(mask>>i)&1;s.push_back({i,1024,1,k,n,0,k});n+=1+k;}
 size_t i=0;int total=0;while(i<s.size()){size_t j=nc_verify_end(s,i);assert(j>i && j<=4);int m=0;for(;i<j;i++)m+=s[i].size();assert(m<=4);total+=m;}assert(total==n);
 }}