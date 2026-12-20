#include "tokenizer.hpp"
#include <iostream>
#include <algorithm>
#include <cassert>
int main(int argc,char** argv){
 Tokenizer t;assert(argc==2&&t.load(argv[1]));
 ChatTemplateOptions o;o.enable_thinking=false;o.effort=ThinkEffort::Off;
 std::vector<ChatMessage> m={{"user","Reply only violet"}};
 auto a=t.encode_chat("nemochonk",m,o);auto ids=t.encode("violet",false,false);a.insert(a.end(),ids.begin(),ids.end());
 m.push_back({"assistant","violet"});m.push_back({"user","Repeat the project name only."});auto b=t.encode_chat("nemochonk",m,o);
 auto idx=std::mismatch(a.begin(),a.end(),b.begin(),b.end()).first-a.begin();
 std::cout<<"matched="<<idx<<" required="<<a.size()<<" answer_tokens="<<ids.size()<<" last_prompt="<<a[a.size()-ids.size()-2]<<","<<a[a.size()-ids.size()-1]<<" at replay="<<b[a.size()-ids.size()-2]<<","<<b[a.size()-ids.size()-1]<<"\n";
 return idx==int(a.size())?0:1;
}
