#pragma once

// AME_DESCRIPTOR_AUDIT: descriptor memory that names a destroyed image view.
//
// A descriptor buffer holds copies of view descriptors; nothing ties a copy to the view's lifetime. On NVIDIA a
// sampled or storage image descriptor is a 4-byte texture header index whose header keeps the destroyed image's
// address until the driver gives the index to another view (hundreds of view creations later), so a copy that
// outlives its view reads freed memory long after the image went. The audit keeps the descriptor bytes of every
// live image view the image cache made and of the views destroyed since, checks each descriptor written (every
// vkGetDescriptorEXT goes through it, and the bindless pool's commits from its shadow) against them, and scans the
// descriptor memory the GPU may read on request. Bytes that equal a destroyed view's and no live view's are stale.
// Descriptor arenas are not matched by bytes (an NVIDIA image descriptor is a small integer that a storage buffer
// descriptor's range or a typed buffer table's record count equals often): every image descriptor written into
// watched memory (the arenas, the bindless pool's shadow) is noted with the view it was made from. A view destroyed
// while watched memory still names it is reported then, with where; the arenas in use are also checked on request.
// Commands also name images without a descriptor (copies, clears, attachments, depth plane fills, uploads): the
// command buffers that recorded such a command are noted with the image, and an image destroyed while one of them is
// still recording or its submission has not completed is reported.

#include <vulkan/vulkan.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ame::xbox::d3d12
{
    class DescriptorAudit
    {
      public:
        DescriptorAudit(VkDevice device, PFN_vkGetDescriptorEXT get_descriptor, size_t sampled_size,
                        size_t storage_size);
        ~DescriptorAudit();
        DescriptorAudit(const DescriptorAudit&) = delete;
        DescriptorAudit& operator=(const DescriptorAudit&) = delete;

        // The vkGetDescriptorEXT callers use while the audit runs: the driver's, then a check of what it wrote.
        static PFN_vkGetDescriptorEXT checkedGetDescriptor() noexcept;

        // A view of VkGuestImage `image_id` made with `usage` (VkImageViewUsageCreateInfo), live from now.
        void viewCreated(VkImageView view, uint64_t image_id, VkImageUsageFlags usage);
        // Called before vkDestroyImageView.
        void viewDestroyed(VkImageView view);
        // VkImageCache::destroy: `views` are the image's views it destroys. A view made for the image that is not
        // among them outlives the image (its header keeps the freed address): logged.
        void imageDestroyed(uint64_t image_id, std::span<const VkImageView> views);

        // A descriptor fetched for `view`: one destroyed (and not made again since) is logged.
        void checkView(VkImageView view);
        // A descriptor of `type` written to GPU-visible descriptor memory by `writer`.
        void checkWrite(const char* writer, VkDescriptorType type, const uint8_t* bytes, size_t size);

        struct StaleHit
        {
            uint64_t image_id{0};
            double age_s{0}; // since the view was destroyed
            VkDescriptorType type{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
        };
        // The destroyed view whose descriptor `bytes` are (no live view's), if any.
        bool stale(const uint8_t* bytes, size_t size, VkDescriptorType type, StaleHit& hit);
        // Watched memory [base, base + size) of `kind` (a static string) handed to a new user (an arena acquired, the
        // pool's shadow made): the image descriptors noted in it are gone.
        void regionReset(const uint8_t* base, size_t size, const char* kind);
        void regionRemoved(const uint8_t* base);
        // Describes watched memory at `base` (an arena's submission) in destroy-time reports. Called without the
        // audit's lock.
        void setRegionDescriber(std::function<std::string(const uint8_t* base)> describe);
        // The descriptor of `view` (`type`) written at `at` (vkGetDescriptorEXT notes every one); kept when it lies
        // in watched memory.
        void imageDescriptorWritten(const uint8_t* at, VkDescriptorType type, VkImageView view);
        // [at, at + size) of watched memory overwritten with something else (a null descriptor copied in).
        void descriptorsCleared(const uint8_t* at, size_t size);
        // The image descriptors noted in [mapped, mapped + size) whose view has been destroyed since they were
        // written: logs up to `max_logged` as `region` +offset and returns the count.
        size_t scan(const char* region, const uint8_t* mapped, size_t size, size_t max_logged);

        // Non-descriptor references. `cb` (from VkBackend::beginCommands) records a command that names VkGuestImage
        // `image_id` directly.
        void imageReferenced(VkCommandBuffer cb, uint64_t image_id);
        // `cbs` were submitted as `value` of queue `queue` (VkQueueState::index): their references last until the
        // queue's progress reaches it.
        void commandsSubmitted(std::span<const VkCommandBuffer> cbs, uint32_t queue, uint64_t value);
        // `cb` was begun or freed unsubmitted: what a command buffer with its handle referenced is gone.
        void commandsReset(VkCommandBuffer cb);
        // The progress value queue `queue` has reached. Called with the audit's lock held.
        void setQueueProgress(std::function<uint64_t(uint32_t queue)> progress);

        size_t sampledSize() const noexcept { return sampled_size_; }
        size_t storageSize() const noexcept { return storage_size_; }
        // Stale descriptors written and found so far (tests).
        uint64_t staleWrites() const noexcept;
        uint64_t leakedViews() const noexcept;
        // Image descriptors in watched memory whose view was destroyed while they were there.
        uint64_t heldAtDestroy() const noexcept;
        // Images destroyed while a command buffer that names them was recording or in flight.
        uint64_t referencedAtDestroy() const noexcept;

      private:
        struct ViewBytes
        {
            uint64_t image_id{0};
            uint64_t sampled{0}; // descriptor hashes, 0 when the view has no such usage
            uint64_t storage{0};
            uint64_t generation{0}; // tells a handle the driver gave again from the view destroyed before
        };
        struct DestroyedHandle
        {
            uint64_t image_id{0};
            uint64_t generation{0};
            std::chrono::steady_clock::time_point at{};
        };
        struct WatchedImage
        {
            VkImageView view{VK_NULL_HANDLE};
            uint64_t generation{0};
            uint64_t image_id{0};
            VkDescriptorType type{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
            std::chrono::steady_clock::time_point written{};
        };
        struct Destroyed
        {
            uint64_t image_id{0};
            uint64_t seq{0}; // destroyed_seq_ then
            std::chrono::steady_clock::time_point at{};
            VkDescriptorType type{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
        };

        uint64_t keyOf(VkDescriptorType type, const uint8_t* bytes, size_t size) const noexcept;
        uint64_t describe(VkImageView view, VkDescriptorType type);
        void report(const std::string& what, bool with_stack);
        bool staleLocked(uint64_t key, StaleHit& hit) const;
        void unindexLocked(VkImageView view, uint64_t image_id);
        struct HeldView
        {
            const uint8_t* base{nullptr};
            size_t offset{0};
            const char* kind{""};
            VkDescriptorType type{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
            double written_s{0};
            VkImageView view{VK_NULL_HANDLE};
            uint64_t image_id{0};
        };
        // `held`: the watched memory that still names the view.
        void viewDestroyedLocked(VkImageView view, std::vector<HeldView>& held);

        VkDevice device_{VK_NULL_HANDLE};
        PFN_vkGetDescriptorEXT get_descriptor_{nullptr};
        size_t sampled_size_{0};
        size_t storage_size_{0};
        mutable std::mutex mutex_{};
        std::unordered_map<VkImageView, ViewBytes> live_views_{};
        std::unordered_map<uint64_t, uint32_t> live_keys_{}; // descriptor hash -> live views with it
        std::unordered_map<uint64_t, std::vector<VkImageView>> by_image_{}; // live views by image id
        // Destroyed views' descriptors by hash (the newest destruction), and the order they go out of the history.
        std::unordered_map<uint64_t, Destroyed> destroyed_{};
        std::deque<std::pair<uint64_t, uint64_t>> destroyed_order_{}; // {hash, seq}
        uint64_t destroyed_seq_{0};
        std::unordered_map<VkImageView, DestroyedHandle> destroyed_handles_{}; // while in the history
        std::deque<VkImageView> destroyed_handle_order_{};
        uint64_t view_generation_{0};
        struct Region
        {
            size_t size{0};
            const char* kind{""};
        };
        void eraseImagesLocked(const uint8_t* first, const uint8_t* last);
        std::map<const uint8_t*, Region> regions_{};             // watched memory by base
        std::map<const uint8_t*, WatchedImage> watched_images_{};    // image descriptors written in it
        std::function<std::string(const uint8_t*)> describe_region_{};
        std::unordered_map<VkImageView, std::unordered_set<const uint8_t*>> watched_by_view_{};
        struct SubmittedRefs
        {
            uint32_t queue{0};
            uint64_t value{0};
            std::vector<uint64_t> image_ids{}; // sorted
        };
        std::unordered_map<VkCommandBuffer, std::unordered_set<uint64_t>> recording_refs_{};
        std::deque<SubmittedRefs> submitted_refs_{};
        void pruneSubmittedLocked();
        std::function<uint64_t(uint32_t)> queue_progress_{};
        uint64_t referenced_at_destroy_{0};
        uint64_t stale_writes_{0};
        uint64_t leaked_views_{0};
        uint64_t held_at_destroy_{0};
        uint64_t reports_{0};
    };
} // namespace ame::xbox::d3d12
