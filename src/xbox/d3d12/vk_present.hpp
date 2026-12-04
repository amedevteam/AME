#pragma once

// Swapchain presentation for PresentX, direct or relayed through the display GPU.

#include "xbox/d3d12/overlay.hpp"
#include "xbox/d3d12/present_color.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/display_hdr.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ame::xbox::d3d12
{
    // Guest memory shown as a linear image (UMA: `va` is the resource's GPU and CPU address), or a shadow image.
    struct PresentSource
    {
        uint64_t va{0};
        uint64_t size{0};
        uint32_t width{0};
        uint32_t height{0};
        uint32_t row_texels{0}; // pitch in texels
        VkFormat format{VK_FORMAT_UNDEFINED};
        VkRect2D src{}; // region of the image to show
        uint32_t color_space{kDxgiColorSpaceRgbFullG22P709}; // DXGI_COLOR_SPACE_TYPE of the PresentX plane
        // A Vulkan image holding the contents (d3d12_xs shadow image, in VK_IMAGE_LAYOUT_GENERAL, of `format`):
        // shown instead of the guest memory.
        VkImage image{VK_NULL_HANDLE};
    };

    // The swapchain format for `formats` (what the surface offers): HDR10 (A2B10G10R10 / A2R10G10B10 with
    // VK_COLOR_SPACE_HDR10_ST2084_EXT), else scRGB (R16G16B16A16_SFLOAT, extended sRGB linear) when `want_hdr` and
    // `usable` accepts it, otherwise an 8-bit UNORM sRGB format as before, else the first format. `usable` says
    // whether the presenter can compose into a format.
    struct SurfaceChoice
    {
        VkSurfaceFormatKHR format{};
        PresentTarget target{PresentTarget::sdr};
    };
    SurfaceChoice chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats, bool want_hdr,
                                         const std::function<bool(VkFormat)>& usable);

    const char* vkFormatName(VkFormat format) noexcept;
    const char* vkColorSpaceName(VkColorSpaceKHR color_space) noexcept;

    // Text and logo overlays drawn over a presented frame (overlay.hpp).
    struct PresentOverlays
    {
        std::string_view bottom_left{};   // compile progress
        std::string_view logo_version{};  // startup logo (top-left)
        std::string_view debug_info{};    // F12 debug HUD (top-left, below logo if shown)
        std::string_view notifications{}; // toast notifications (top-right)
    };

    class VkPresenter
    {
      public:
        // `windowExtent` returns the window's drawable size; it is used when the surface leaves the extent to the
        // swapchain (Wayland) and to notice resizes. Null when the backend has no surface or setup fails.
        // `hdr` as for setHdr().
        static std::unique_ptr<VkPresenter> create(VkBackend& vk, std::function<VkExtent2D()> window_extent,
                                                    const std::optional<HdrLuminance>& hdr = std::nullopt);
        ~VkPresenter();

        VkPresenter(const VkPresenter&) = delete;
        VkPresenter& operator=(const VkPresenter&) = delete;

        // Shows `source` (with optional premultiplied-alpha `overlay` composited on top) letterboxed in the window
        // once everything submitted to `after` so far has completed; without a source the frame is black. Non-empty
        // fields of `overlays` are drawn on top of the frame.
        bool present(const PresentSource* source, VkQueueState& after, const PresentOverlays& overlays = {},
                     const PresentSource* overlay = nullptr);

        // HDR output for a title that enabled HDR, mastered for `hdr->max_tone_map_luminance`; nullopt = SDR. The
        // swapchain is recreated before the next present when this changes what it should be.
        void setHdr(const std::optional<HdrLuminance>& hdr);
        PresentTarget target() const noexcept { return target_; }

        VkExtent2D extent() const noexcept { return extent_; }
        const char* presentModeName() const noexcept;
        // "direct" or "relayed to <display GPU>".
        const std::string& route() const noexcept { return route_; }

      private:
        explicit VkPresenter(VkBackend& vk) : vk_(vk) {}

        struct Image
        {
            VkImage image{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkFormat format{VK_FORMAT_UNDEFINED};
            uint32_t width{0};
            uint32_t height{0};
        };

        // The device that owns the swapchain: the render device itself, or a second device on the display GPU.
        struct Display
        {
            VkPhysicalDevice physical{VK_NULL_HANDLE};
            VkDevice device{VK_NULL_HANDLE};
            VkQueue queue{VK_NULL_HANDLE};
            uint32_t family{0};
            bool owned{false}; // a second device (relay mode)
            VkCommandPool pool{VK_NULL_HANDLE};
            VkSemaphore timeline{VK_NULL_HANDLE}; // relay mode: one value per display submission
            uint64_t submitted{0};
            PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_properties{nullptr};
            PFN_vkSetHdrMetadataEXT set_hdr_metadata{nullptr}; // null without VK_EXT_hdr_metadata
        };

        // The colour conversion and dual-plane compositing pass on the render device (present_color.comp).
        struct ConvertPass
        {
            VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};
            VkPipelineLayout layout{VK_NULL_HANDLE};
            VkPipeline pipeline{VK_NULL_HANDLE};
            VkSampler sampler{VK_NULL_HANDLE};
            VkDescriptorPool pool{VK_NULL_HANDLE};
            VkDescriptorSet sets[2][2]{}; // [frame slot][plane: 0 background, 1 overlay]
            VkImageView source_views[2][2]{};
            VkImageView output_view{VK_NULL_HANDLE};
            bool failed{false};
        };

        // Host memory both devices import (relay mode): the render device writes the composed frame, the display
        // device copies it into the swapchain image.
        struct Relay
        {
            void* host{nullptr};
            size_t bytes{0};
            VkBuffer render_buffer{VK_NULL_HANDLE};
            VkDeviceMemory render_memory{VK_NULL_HANDLE};
            VkBuffer display_buffer{VK_NULL_HANDLE};
            VkDeviceMemory display_memory{VK_NULL_HANDLE};
            // Set when that side could not import `host` and uses its own mapped memory, copied through `host`.
            void* render_mapped{nullptr};
            void* display_mapped{nullptr};
            Image composed{}; // render device, swapchain format and extent
        };

        struct FrameSlot
        {
            VkSemaphore acquired{VK_NULL_HANDLE};
            VkCommandBuffer display_commands{VK_NULL_HANDLE}; // relay mode
            uint64_t used_by{0}; // direct: universal-queue progress; relay: display timeline value
        };

        // Waiting for the GPU to release present objects: false when it did not within the timeout or a device
        // was lost. Nothing those objects back is reused or destroyed until a wait for it succeeds.
        bool waitSlot(const FrameSlot& slot);
        bool waitDisplayValue(uint64_t value);
        bool waitDisplayIdle();
        // vkAcquireNextImageKHR into `slot.acquired`, recreating an out-of-date swapchain (direct mode only).
        bool acquireImage(FrameSlot& slot, uint32_t& index);
        // Destroys a render-device image (and view) once the GPU work recorded so far has completed.
        void retireImage(Image& img, VkImageView view = VK_NULL_HANDLE);

        bool openDisplayDevice(VkPhysicalDevice physical);
        bool createSwapchain();
        void destroySwapchain(VkSwapchainKHR swapchain);
        bool createRelay();
        void destroyRelay();
        bool makeImage(Image& img, VkFormat format, uint32_t width, uint32_t height,
                        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        void destroyImage(Image& img);
        VkExtent2D wantedExtent() const;
        std::optional<VkGpuRange> prepareStaging(const PresentSource* source, Image& staging);
        void compose(VkCommandBuffer cb, VkImage target, const PresentSource* source,
                     const std::optional<VkGpuRange>& range, const PresentSource* overlay,
                     const std::optional<VkGpuRange>& overlay_range, uint32_t slot);
        bool createConvertPass();
        void destroyConvertPass();
        // Converts `src` (of `src_format`, in `src_layout`) inside `rect` from `encoding` to the swapchain's into
        // converted_ (or composites over converted_ when `blend` is true); false when the pass is unavailable.
        bool recordConvert(VkCommandBuffer cb, uint32_t slot, uint32_t plane, VkImage src, VkFormat src_format,
                           VkImageLayout src_layout, const VkRect2D& rect, const ColorEncoding& encoding, bool blend,
                           bool final_pass);
        SurfaceChoice chooseFormat() const;
        bool usableFormat(VkFormat format) const;
        // An SDR colour (sRGB, 0..1) as the swapchain encodes it.
        Rgb targetColor(Rgb srgb) const noexcept;
        void applyHdrMetadata();

        VkBackend& vk_;
        Display disp_{};
        Relay relay_{};
        std::string route_{"direct"};
        std::function<VkExtent2D()> window_extent_{};
        VkSwapchainKHR swapchain_{VK_NULL_HANDLE};
        VkSurfaceFormatKHR surface_format_{};
        std::vector<VkSurfaceFormatKHR> surface_formats_{};
        PresentTarget target_{PresentTarget::sdr};
        std::optional<HdrLuminance> hdr_{};
        VkPresentModeKHR present_mode_{VK_PRESENT_MODE_FIFO_KHR};
        VkExtent2D extent_{};
        std::vector<VkImage> images_{};
        std::vector<VkSemaphore> rendered_{}; // per swapchain image
        FrameSlot slots_[2]{};
        uint32_t next_slot_{0};
        // Relay mode: universal-queue progress of the last composition into the relay buffer, which every frame
        // waits for before it reuses the buffer, the composed image or a slot's descriptor sets.
        uint64_t relay_composed_{0};
        bool display_lost_{false}; // relay mode: the display device reported VK_ERROR_DEVICE_LOST
        bool skip_logged_{false};  // a skipped frame was logged since the last frame that went out
        Image staging_{};         // the background source copied out of guest memory
        Image staging_overlay_{}; // the overlay plane copied out of guest memory
        Image converted_{};       // RGBA16F output of the conversion / compositing pass
        ConvertPass convert_{};
        uint32_t unconvertible_logged_{0}; // DXGI colour space + 1 of the last plane that could not be converted
        std::unique_ptr<VkTextOverlay> overlay_{};
        bool stale_{false}; // recreate the swapchain before the next present
        uint64_t frames_since_size_check_{0};
    };

    // DXGI format of a presentable resource -> the Vulkan format its bytes are copied as (UNORM for sRGB formats: the
    // bytes are already display-encoded). VK_FORMAT_UNDEFINED when it cannot be shown.
    VkFormat presentFormatFromDxgi(uint32_t dxgi) noexcept;
} // namespace ame::xbox::d3d12
