#pragma once

// Frame dumps for AME_PRESENT_DUMP.

#include "xbox/d3d12/vk_backend.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ame::xbox::d3d12
{
    struct Rgba8Image
    {
        uint32_t width{0};
        uint32_t height{0};
        std::vector<uint8_t> pixels{}; // width * height * 4

        // Per-channel min, max and mean of the converted pixels.
        struct Stats
        {
            std::array<uint8_t, 4> min{};
            std::array<uint8_t, 4> max{};
            std::array<double, 4> mean{};
        };
        Stats channelStats() const noexcept;
    };

    // Whether readImageRgba8 can convert `format`.
    bool frameDumpSupported(VkFormat format) noexcept;

    // Copies the image on the universal queue once `after` has finished its submitted work; null on failure or for an
    // unsupported format. Blocks until the copy completes.
    std::optional<Rgba8Image> readImageRgba8(VkBackend& vk, VkImage image, VkFormat format, uint32_t width,
                                                uint32_t height, VkQueueState& after);

    bool writePng(const std::filesystem::path& path, const Rgba8Image& image);
    // Writes the PNG and logs its channel statistics; `what` names it in the log.
    void writeDump(const std::filesystem::path& path, const Rgba8Image& image, const char* what);

    // A copy of an image recorded into a command buffer (barriers around it), read once that work has completed.
    struct ImageReadback
    {
        VkBackend* vk{nullptr};
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        void* mapped{nullptr};
        VkFormat format{VK_FORMAT_UNDEFINED};
        uint32_t width{0};
        uint32_t height{0};
        std::string name{}; // file name the dump goes to
        std::string what{}; // log description

        ImageReadback() = default;
        ImageReadback(const ImageReadback&) = delete;
        ImageReadback& operator=(const ImageReadback&) = delete;
        ~ImageReadback() { release(); }
        void release() noexcept;
    };
    // Null for unsupported formats or when no host-visible memory is left.
    // `width` and `height` are those of level `mip`.
    std::unique_ptr<ImageReadback> recordReadback(VkBackend& vk, VkCommandBuffer cb, VkImage image, VkFormat format,
                                                    uint32_t width, uint32_t height, uint32_t mip = 0);
    Rgba8Image finishReadback(const ImageReadback& readback);

    // Per-submission dumps for one frame (AME_PRESENT_DUMP ...,passes): PresentX arms it for the next frame,
    // and every ExecuteCommandLists until the next PresentX waits for its work and dumps the images it wrote.
    struct PassDump
    {
        std::mutex mutex{};
        std::atomic<bool> armed{false};
        std::filesystem::path dir{};
        uint64_t frame{0};
        uint32_t submission{0};
        bool draws{false}; // also each colour target after every draw (AME_PRESENT_DUMP ...,draws)
        bool draw_log{false}; // log every draw's shaders, state, root tables and constants (...,drawlog)
        // Read back each submission's touched targets (...,passes). Without it an armed frame only logs draws.
        std::atomic<bool> pass_targets{false};
    };
    PassDump& passDumps();
    // Dumps `image` (level 0, layer 0) to `path` and logs its channel statistics; `what` names it in the log.
    void dumpImage(VkBackend& vk, VkQueueState& after, const std::filesystem::path& path, VkImage image, VkFormat format,
                    uint32_t width, uint32_t height, const char* what);
} // namespace ame::xbox::d3d12
