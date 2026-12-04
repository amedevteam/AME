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
#include <span>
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
        uint64_t bytes{0};  // of `memory`
        std::string name{}; // file name the dump goes to
        std::string what{}; // log description

        ImageReadback() = default;
        ImageReadback(const ImageReadback&) = delete;
        ImageReadback& operator=(const ImageReadback&) = delete;
        ~ImageReadback() { release(); }
        void release() noexcept;
    };
    // Null for unsupported formats or when no host-visible memory is left.
    // `width` and `height` are those of level `mip`; a 3D image's `depth` slices are read stacked top to bottom.
    std::unique_ptr<ImageReadback> recordReadback(VkBackend& vk, VkCommandBuffer cb, VkImage image, VkFormat format,
                                                    uint32_t width, uint32_t height, uint32_t mip = 0,
                                                    uint32_t depth = 1);
    // Level `mip` of layer 0 as stored (blocks for a block-compressed format): `width` x `height` texels of the
    // level, `bytes` their size (`width` = bytes, format undefined).
    std::unique_ptr<ImageReadback> recordRawReadback(VkBackend& vk, VkCommandBuffer cb, VkImage image, uint32_t mip,
                                                       uint32_t width, uint32_t height, VkDeviceSize bytes);
    // `bytes` of a buffer as the GPU holds them at this point of `cb` (`width` = bytes, format undefined).
    std::unique_ptr<ImageReadback> recordBufferReadback(VkBackend& vk, VkCommandBuffer cb, VkBuffer src,
                                                          VkDeviceSize offset, VkDeviceSize bytes);
    // Zeroed host memory for readbacks recorded into it piecewise (`width` = bytes, format undefined).
    std::unique_ptr<ImageReadback> allocateHostReadback(VkBackend& vk, VkDeviceSize bytes);
    // Single texels of colour targets (level 0, layer 0) into `dst`: texel p of target t at
    // offset + kPixelStride * (t * pixels + p), left as it was for a pixel outside the target.
    struct PixelTarget
    {
        VkImage image{VK_NULL_HANDLE};
        uint32_t width{0};
        uint32_t height{0};
    };
    inline constexpr uint32_t kPixelStride = 16;
    void recordPixelReadback(VkCommandBuffer cb, const ImageReadback& dst, VkDeviceSize offset,
                             std::span<const PixelTarget> targets, std::span<const std::array<uint32_t, 2>> pixels);
    Rgba8Image finishReadback(const ImageReadback& readback);
    // Readbacks holding memory now, and the most held at once since resetReadbackPeak().
    uint32_t readbacksHeld() noexcept;
    uint32_t readbacksPeak() noexcept;
    void resetReadbackPeak() noexcept;

    // Per-submission dumps for one frame (AME_PRESENT_DUMP ...,passes): PresentX arms it for the next frame,
    // and every ExecuteCommandLists until the next PresentX waits for its work and dumps the images it wrote.
    struct PassDump
    {
        std::mutex mutex{};
        std::atomic<bool> armed{false};
        std::filesystem::path dir{};
        uint64_t frame{0};
        std::atomic<uint32_t> submission{0};
        bool draws{false}; // also each colour target after every draw (AME_PRESENT_DUMP ...,draws)
        bool draw_log{false}; // log every draw's shaders, state, root tables and constants (...,drawlog)
        // Read back each submission's touched targets (...,passes). Without it an armed frame only logs draws.
        std::atomic<bool> pass_targets{false};
        bool raw{false}; // pass targets also as raw texels (<name>.bin) beside the PNG (...,raw)
        // AME_TRACE_DUMP=<dir>,snap: PresentX calls left in which traced dispatches dump (the snapshot's frame and
        // the ones before it, as culling may run a frame ahead or read the previous frame's depth).
        std::atomic<uint32_t> trace_frames{0};
    };
    PassDump& passDumps();
    // Dumps `image` (level 0, layer 0; every slice of a 3D image of `depth`, stacked) to `path` and logs its
    // channel statistics; `what` names it in the log.
    void dumpImage(VkBackend& vk, VkQueueState& after, const std::filesystem::path& path, VkImage image, VkFormat format,
                    uint32_t width, uint32_t height, const char* what, bool raw = false, uint32_t depth = 1);
    // `rb`'s texels as they are in memory (width * height * texel bytes) to `png_path` with the extension .bin: an
    // 8-bit PNG of HDR colour loses the dark range.
    void writeRawTexels(const std::filesystem::path& png_path, const ImageReadback& rb);
} // namespace ame::xbox::d3d12
