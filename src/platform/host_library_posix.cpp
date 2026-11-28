#include "platform/host_library.hpp"

#include <dlfcn.h>
#include <stdlib.h>

namespace ame::platform
{
    void* loadHostLibrary(const std::string& path, std::string* error)
    {
        void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!lib && error)
        {
            const char* msg = dlerror();
            *error = msg ? msg : "dlopen failed";
        }
        return lib;
    }

    void* hostLibrarySymbol(void* library, const char* name)
    {
        return library ? dlsym(library, name) : nullptr;
    }

    bool setHostEnvironment(const char* name, const char* value)
    {
        return setenv(name, value, 1) == 0;
    }
} // namespace ame::platform
