#include "platform/host_library.hpp"

#include <windows.h>

namespace ame::platform
{
    void* loadHostLibrary(const std::string& path, std::string* error)
    {
        HMODULE lib = LoadLibraryA(path.c_str());
        if (!lib && error)
        {
            *error = "LoadLibrary failed (" + std::to_string(GetLastError()) + ")";
        }
        return reinterpret_cast<void*>(lib);
    }

    void* hostLibrarySymbol(void* library, const char* name)
    {
        return library ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name)) : nullptr;
    }

    bool setHostEnvironment(const char* name, const char* value)
    {
        return SetEnvironmentVariableA(name, value) != 0;
    }
} // namespace ame::platform
