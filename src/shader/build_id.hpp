#pragma once

#include <string_view>

namespace ame::shader
{
    // Identifies the translator build: the hex MD5 of the translator sources, generated at build time by
    // tools/shaders/translatorBuildId.cmake (target ame_shader_build_id). Translation results persisted by one
    // build are only reused by a build with the same id.
    std::string_view translatorBuildId() noexcept;
} // namespace ame::shader
