#pragma once
#include <string_view>
namespace b7 {
struct Profile { std::string_view name; int slots, window; };
inline constexpr Profile profiles[]={{"4x32k",4,32768},{"4x64k",4,65536},{"2x128k",2,131072}};
inline constexpr bool allowed(std::string_view name,int slots,int window,bool b2,int depth,int chunk,bool thinking) {
    if (!b2 || depth<0 || depth>1 || chunk!=128 || thinking) return false;
    for(auto p:profiles)
        if(name==p.name && slots==p.slots && window==p.window)
            return slots*window<=262144;
    return false;
}
}
