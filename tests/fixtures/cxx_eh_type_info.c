// type_info's vftable normally comes from MSVC's static vcruntime.lib, not vcruntime140.dll. RTTI type
// descriptors only need its address; the EH runtime matches types by decorated name and never calls it.
const void* const ame_type_info_vftable[2] __asm__("??_7type_info@@6B@") = {0, 0};
