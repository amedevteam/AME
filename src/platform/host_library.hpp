#pragma once

// Host shared libraries and process environment, for optional host tools.

#include <string>

namespace ame::platform
{
    // Loads a host shared library; null (with `error` set) on failure. Libraries are never unloaded.
    void* loadHostLibrary(const std::string& path, std::string* error = nullptr);
    void* hostLibrarySymbol(void* library, const char* name);
    // Sets an environment variable of the runtime process (visible to libraries loaded afterwards).
    bool setHostEnvironment(const char* name, const char* value);
} // namespace ame::platform
