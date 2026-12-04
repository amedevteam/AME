#include "xbox/d3d12/descriptor_audit.hpp"

#include "common/hash.hpp"
#include "common/log.hpp"
#include "platform/native_exec.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <iterator>

#include <execinfo.h>

namespace ame::xbox::d3d12
{
    namespace
    {
        // Views destroyed within this many destructions back are remembered: on NVIDIA an index comes back to a new
        // view only after hundreds of view creations, and a stale copy is found while it still names the old image.
        constexpr size_t kDestroyedHistory = 1u << 18;
        constexpr uint64_t kReportsWithStack = 64;
        constexpr uint64_t kReports = 4096;

        std::atomic<DescriptorAudit*> g_audit{nullptr};
        PFN_vkGetDescriptorEXT g_driver{nullptr};

        bool isImageType(VkDescriptorType t) noexcept
        {
            return t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                   t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        }

        const char* typeName(VkDescriptorType t) noexcept
        {
            return t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? "storage" : "sampled";
        }

        void VKAPI_PTR checkedGetDescriptorImpl(VkDevice device, const VkDescriptorGetInfoEXT* info, size_t size,
                                                void* out)
        {
            g_driver(device, info, size, out);
            DescriptorAudit* audit = g_audit.load(std::memory_order_acquire);
            if (audit && info && isImageType(info->type))
            {
                if (info->data.pSampledImage)
                {
                    audit->checkView(info->data.pSampledImage->imageView);
                }
                audit->checkWrite("vkGetDescriptorEXT", info->type, static_cast<const uint8_t*>(out), size);
                audit->imageDescriptorWritten(static_cast<const uint8_t*>(out), info->type,
                                              info->data.pSampledImage ? info->data.pSampledImage->imageView
                                                                       : VK_NULL_HANDLE);
            }
        }
    } // namespace

    DescriptorAudit::DescriptorAudit(VkDevice device, PFN_vkGetDescriptorEXT get_descriptor, size_t sampled_size,
                                     size_t storage_size)
        : device_(device), get_descriptor_(get_descriptor), sampled_size_(sampled_size), storage_size_(storage_size)
    {
        g_driver = get_descriptor;
        g_audit.store(this, std::memory_order_release);
        AME_LOG_INFO("d3d12_xs", "descriptor audit on (AME_DESCRIPTOR_AUDIT): %zu-byte sampled, %zu-byte storage image "
                                 "descriptors",
                     sampled_size, storage_size);
    }

    DescriptorAudit::~DescriptorAudit()
    {
        DescriptorAudit* self = this;
        g_audit.compare_exchange_strong(self, nullptr, std::memory_order_acq_rel);
        AME_LOG_INFO("d3d12_xs", "descriptor audit: %llu stale descriptor writes, %llu views outlived their image",
                     static_cast<unsigned long long>(stale_writes_), static_cast<unsigned long long>(leaked_views_));
    }

    PFN_vkGetDescriptorEXT DescriptorAudit::checkedGetDescriptor() noexcept
    {
        return &checkedGetDescriptorImpl;
    }

    uint64_t DescriptorAudit::keyOf(VkDescriptorType type, const uint8_t* bytes, size_t size) const noexcept
    {
        // A sampled and a storage descriptor may share bytes and not views: the type is part of the key.
        const uint8_t t = type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? 1u : 0u;
        const uint64_t k = fnv1a(bytes, size, fnv1a(&t, 1u));
        return k != 0 ? k : 1u;
    }

    uint64_t DescriptorAudit::describe(VkImageView view, VkDescriptorType type)
    {
        const size_t size = type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? storage_size_ : sampled_size_;
        std::array<uint8_t, 64> bytes{};
        if (size == 0 || size > bytes.size())
        {
            return 0;
        }
        VkDescriptorImageInfo di{};
        di.imageView = view;
        di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = type;
        gi.data.pSampledImage = &di; // pStorageImage shares the union member's type
        get_descriptor_(device_, &gi, size, bytes.data());
        return keyOf(type, bytes.data(), size);
    }

    void DescriptorAudit::viewCreated(VkImageView view, uint64_t image_id, VkImageUsageFlags usage)
    {
        if (view == VK_NULL_HANDLE)
        {
            return;
        }
        ViewBytes v{};
        v.image_id = image_id;
        v.sampled = (usage & VK_IMAGE_USAGE_SAMPLED_BIT) ? describe(view, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) : 0u;
        v.storage = (usage & VK_IMAGE_USAGE_STORAGE_BIT) ? describe(view, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) : 0u;
        std::lock_guard lock(mutex_);
        if (auto it = live_views_.find(view); it != live_views_.end())
        {
            // Published since: only the image id may be new.
            if (image_id != 0 && it->second.image_id != image_id)
            {
                unindexLocked(view, it->second.image_id);
                it->second.image_id = image_id;
                by_image_[image_id].push_back(view);
            }
            return;
        }
        for (const uint64_t k : {v.sampled, v.storage})
        {
            if (k != 0)
            {
                ++live_keys_[k];
            }
        }
        destroyed_handles_.erase(view);
        v.generation = ++view_generation_;
        live_views_.emplace(view, v);
        if (image_id != 0)
        {
            by_image_[image_id].push_back(view);
        }
    }

    void DescriptorAudit::unindexLocked(VkImageView view, uint64_t image_id)
    {
        if (image_id == 0)
        {
            return;
        }
        if (auto it = by_image_.find(image_id); it != by_image_.end())
        {
            std::erase(it->second, view);
            if (it->second.empty())
            {
                by_image_.erase(it);
            }
        }
    }

    void DescriptorAudit::viewDestroyed(VkImageView view)
    {
        std::vector<HeldView> held;
        std::function<std::string(const uint8_t*)> describe;
        {
            std::lock_guard lock(mutex_);
            viewDestroyedLocked(view, held);
            if (!held.empty())
            {
                describe = describe_region_;
                held_at_destroy_ += held.size();
            }
        }
        for (const HeldView& h : held)
        {
            const std::string where = describe ? describe(h.base) : std::string{};
            char what[320];
            std::snprintf(what, sizeof(what),
                          "view 0x%llX of image id %llu destroyed while %s 0x%llX+0x%zX%s%s still holds its %s "
                          "descriptor, written %.3f s ago",
                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(h.view)),
                          static_cast<unsigned long long>(h.image_id), h.kind,
                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(h.base)), h.offset,
                          where.empty() ? "" : " ", where.c_str(), typeName(h.type), h.written_s);
            report(what, true);
        }
    }

    void DescriptorAudit::viewDestroyedLocked(VkImageView view, std::vector<HeldView>& held)
    {
        const auto it = live_views_.find(view);
        if (it == live_views_.end())
        {
            return;
        }
        const ViewBytes v = it->second;
        live_views_.erase(it);
        unindexLocked(view, v.image_id);
        const auto now = std::chrono::steady_clock::now();
        // Arena memory still naming the view: its submission must not be pending (the image cache keeps the image
        // until the queue marks of its last use pass), or something wrote it without the image knowing.
        if (const auto by = watched_by_view_.find(view); by != watched_by_view_.end())
        {
            for (const uint8_t* at : by->second)
            {
                const auto e = watched_images_.find(at);
                if (e == watched_images_.end() || e->second.generation != v.generation)
                {
                    continue;
                }
                const auto r = std::prev(regions_.upper_bound(at));
                HeldView h{};
                h.base = r->first;
                h.offset = static_cast<size_t>(at - r->first);
                h.kind = r->second.kind;
                h.type = e->second.type;
                h.written_s = std::chrono::duration<double>(now - e->second.written).count();
                h.view = view;
                h.image_id = v.image_id;
                held.push_back(h);
            }
        }
        for (const auto& [k, type] : {std::pair{v.sampled, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
                                      std::pair{v.storage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}})
        {
            if (k == 0)
            {
                continue;
            }
            if (auto lk = live_keys_.find(k); lk != live_keys_.end() && --lk->second == 0)
            {
                live_keys_.erase(lk);
            }
            const uint64_t seq = ++destroyed_seq_;
            destroyed_[k] = {v.image_id, seq, now, type};
            destroyed_order_.emplace_back(k, seq);
        }
        while (destroyed_order_.size() > kDestroyedHistory)
        {
            const auto [old, seq] = destroyed_order_.front();
            destroyed_order_.pop_front();
            // The bytes may have been destroyed again since: only their newest destruction takes the entry along.
            if (auto it = destroyed_.find(old); it != destroyed_.end() && it->second.seq == seq)
            {
                destroyed_.erase(it);
            }
        }
        destroyed_handles_[view] = {v.image_id, v.generation, now};
        destroyed_handle_order_.push_back(view);
        while (destroyed_handle_order_.size() > kDestroyedHistory)
        {
            destroyed_handles_.erase(destroyed_handle_order_.front());
            destroyed_handle_order_.pop_front();
        }
    }

    void DescriptorAudit::imageDestroyed(uint64_t image_id, std::span<const VkImageView> views)
    {
        if (image_id == 0)
        {
            return;
        }
        std::vector<VkImageView> leaked;
        {
            std::lock_guard lock(mutex_);
            if (const auto it = by_image_.find(image_id); it != by_image_.end())
            {
                for (VkImageView view : it->second)
                {
                    if (std::find(views.begin(), views.end(), view) == views.end())
                    {
                        leaked.push_back(view);
                    }
                }
            }
            leaked_views_ += leaked.size();
        }
        for (VkImageView view : leaked)
        {
            char what[160];
            std::snprintf(what, sizeof(what), "view 0x%llX of image id %llu outlives the image (not among its views)",
                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(view)),
                          static_cast<unsigned long long>(image_id));
            report(what, true);
        }
        std::vector<std::string> referencing;
        {
            std::lock_guard lock(mutex_);
            for (const auto& [cb, ids] : recording_refs_)
            {
                if (ids.contains(image_id))
                {
                    char what[160];
                    std::snprintf(what, sizeof(what), "command buffer 0x%llX, still recording",
                                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(cb)));
                    referencing.emplace_back(what);
                }
            }
            pruneSubmittedLocked();
            for (const SubmittedRefs& s : submitted_refs_)
            {
                if (std::binary_search(s.image_ids.begin(), s.image_ids.end(), image_id))
                {
                    char what[160];
                    std::snprintf(what, sizeof(what), "submission %llu of queue %u, not complete",
                                  static_cast<unsigned long long>(s.value), s.queue);
                    referencing.emplace_back(what);
                }
            }
            referenced_at_destroy_ += referencing.empty() ? 0u : 1u;
        }
        for (const std::string& by : referencing)
        {
            report("image id " + std::to_string(image_id) + " destroyed while a command names it directly: " + by,
                   true);
        }
    }

    void DescriptorAudit::imageReferenced(VkCommandBuffer cb, uint64_t image_id)
    {
        if (cb == VK_NULL_HANDLE || image_id == 0)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        recording_refs_[cb].insert(image_id);
    }

    void DescriptorAudit::commandsSubmitted(std::span<const VkCommandBuffer> cbs, uint32_t queue, uint64_t value)
    {
        std::lock_guard lock(mutex_);
        SubmittedRefs refs{.queue = queue, .value = value};
        for (VkCommandBuffer cb : cbs)
        {
            if (const auto it = recording_refs_.find(cb); it != recording_refs_.end())
            {
                refs.image_ids.insert(refs.image_ids.end(), it->second.begin(), it->second.end());
                recording_refs_.erase(it);
            }
        }
        if (value == 0 || refs.image_ids.empty())
        {
            return;
        }
        std::sort(refs.image_ids.begin(), refs.image_ids.end());
        refs.image_ids.erase(std::unique(refs.image_ids.begin(), refs.image_ids.end()), refs.image_ids.end());
        // Completed ones go here too, not only on a destruction: a run that destroys nothing keeps few.
        pruneSubmittedLocked();
        submitted_refs_.push_back(std::move(refs));
    }

    void DescriptorAudit::pruneSubmittedLocked()
    {
        if (!queue_progress_)
        {
            return;
        }
        std::unordered_map<uint32_t, uint64_t> done;
        std::erase_if(submitted_refs_, [&](const SubmittedRefs& s) {
            const auto [it, added] = done.try_emplace(s.queue, 0u);
            if (added)
            {
                it->second = queue_progress_(s.queue);
            }
            return it->second >= s.value;
        });
    }

    void DescriptorAudit::commandsReset(VkCommandBuffer cb)
    {
        std::lock_guard lock(mutex_);
        recording_refs_.erase(cb);
    }

    void DescriptorAudit::setQueueProgress(std::function<uint64_t(uint32_t queue)> progress)
    {
        std::lock_guard lock(mutex_);
        queue_progress_ = std::move(progress);
    }

    uint64_t DescriptorAudit::referencedAtDestroy() const noexcept
    {
        std::lock_guard lock(mutex_);
        return referenced_at_destroy_;
    }

    void DescriptorAudit::checkView(VkImageView view)
    {
        uint64_t image_id = 0;
        {
            std::lock_guard lock(mutex_);
            const auto it = destroyed_handles_.find(view);
            if (view == VK_NULL_HANDLE || live_views_.contains(view) || it == destroyed_handles_.end())
            {
                return;
            }
            image_id = it->second.image_id;
            ++stale_writes_;
        }
        char what[160];
        std::snprintf(what, sizeof(what), "vkGetDescriptorEXT got the descriptor of view 0x%llX of image id %llu after "
                                          "it was destroyed",
                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(view)),
                      static_cast<unsigned long long>(image_id));
        report(what, true);
    }

    bool DescriptorAudit::staleLocked(uint64_t key, StaleHit& hit) const
    {
        if (live_keys_.contains(key))
        {
            return false;
        }
        const auto it = destroyed_.find(key);
        if (it == destroyed_.end())
        {
            return false;
        }
        hit.image_id = it->second.image_id;
        hit.type = it->second.type;
        hit.age_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - it->second.at).count();
        return true;
    }

    bool DescriptorAudit::stale(const uint8_t* bytes, size_t size, VkDescriptorType type, StaleHit& hit)
    {
        const uint64_t key = keyOf(type, bytes, size);
        std::lock_guard lock(mutex_);
        return staleLocked(key, hit);
    }

    void DescriptorAudit::checkWrite(const char* writer, VkDescriptorType type, const uint8_t* bytes, size_t size)
    {
        if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || bytes == nullptr ||
            size != (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? storage_size_ : sampled_size_))
        {
            return;
        }
        StaleHit hit{};
        {
            const uint64_t key = keyOf(type, bytes, size);
            std::lock_guard lock(mutex_);
            if (!staleLocked(key, hit))
            {
                return;
            }
            ++stale_writes_;
        }
        char what[192];
        std::snprintf(what, sizeof(what),
                      "%s wrote the %s descriptor of a view of image id %llu destroyed %.3f s ago (no live view has "
                      "these bytes)",
                      writer, typeName(type), static_cast<unsigned long long>(hit.image_id), hit.age_s);
        report(what, true);
    }

    void DescriptorAudit::eraseImagesLocked(const uint8_t* first_at, const uint8_t* last_at)
    {
        const auto first = watched_images_.lower_bound(first_at);
        const auto last = watched_images_.lower_bound(last_at);
        for (auto it = first; it != last; ++it)
        {
            if (auto by = watched_by_view_.find(it->second.view); by != watched_by_view_.end())
            {
                by->second.erase(it->first);
                if (by->second.empty())
                {
                    watched_by_view_.erase(by);
                }
            }
        }
        watched_images_.erase(first, last);
    }

    void DescriptorAudit::regionReset(const uint8_t* base, size_t size, const char* kind)
    {
        std::lock_guard lock(mutex_);
        regions_[base] = {size, kind};
        eraseImagesLocked(base, base + size);
    }

    void DescriptorAudit::regionRemoved(const uint8_t* base)
    {
        std::lock_guard lock(mutex_);
        if (const auto it = regions_.find(base); it != regions_.end())
        {
            eraseImagesLocked(base, base + it->second.size);
            regions_.erase(it);
        }
    }

    void DescriptorAudit::setRegionDescriber(std::function<std::string(const uint8_t* base)> describe)
    {
        std::lock_guard lock(mutex_);
        describe_region_ = std::move(describe);
    }

    void DescriptorAudit::descriptorsCleared(const uint8_t* at, size_t size)
    {
        std::lock_guard lock(mutex_);
        eraseImagesLocked(at, at + size);
    }

    void DescriptorAudit::imageDescriptorWritten(const uint8_t* at, VkDescriptorType type, VkImageView view)
    {
        if (at == nullptr || type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        const auto r = regions_.upper_bound(at);
        if (r == regions_.begin() || at >= std::prev(r)->first + std::prev(r)->second.size)
        {
            return;
        }
        WatchedImage e{};
        e.view = view;
        e.type = type;
        e.written = std::chrono::steady_clock::now();
        // A view the image cache did not make (or a null descriptor) has no lifetime to check.
        if (const auto v = live_views_.find(view); view != VK_NULL_HANDLE && v != live_views_.end())
        {
            e.generation = v->second.generation;
            e.image_id = v->second.image_id;
        }
        auto [slot, fresh] = watched_images_.try_emplace(at, e);
        if (!fresh)
        {
            if (auto by = watched_by_view_.find(slot->second.view); by != watched_by_view_.end())
            {
                by->second.erase(at);
            }
            slot->second = e;
        }
        if (e.generation != 0)
        {
            watched_by_view_[view].insert(at);
        }
    }

    size_t DescriptorAudit::scan(const char* region, const uint8_t* mapped, size_t size, size_t max_logged)
    {
        if (mapped == nullptr)
        {
            return 0;
        }
        size_t hits = 0;
        std::lock_guard lock(mutex_);
        const auto now = std::chrono::steady_clock::now();
        for (auto it = watched_images_.lower_bound(mapped); it != watched_images_.end() && it->first < mapped + size; ++it)
        {
            const WatchedImage& e = it->second;
            if (e.generation == 0)
            {
                continue;
            }
            if (const auto v = live_views_.find(e.view); v != live_views_.end() && v->second.generation == e.generation)
            {
                continue;
            }
            if (hits++ >= max_logged)
            {
                continue;
            }
            char destroyed[48] = "destroyed (its handle was made again since)";
            if (const auto d = destroyed_handles_.find(e.view);
                d != destroyed_handles_.end() && d->second.generation == e.generation)
            {
                std::snprintf(destroyed, sizeof(destroyed), "destroyed %.3f s ago",
                              std::chrono::duration<double>(now - d->second.at).count());
            }
            AME_LOG_ERROR("d3d12_xs",
                          "descriptor audit: %s +0x%zX holds the %s descriptor of view 0x%llX of image id %llu, "
                          "written %.3f s ago, the view %s",
                          region, static_cast<size_t>(it->first - mapped), typeName(e.type),
                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(e.view)),
                          static_cast<unsigned long long>(e.image_id),
                          std::chrono::duration<double>(now - e.written).count(), destroyed);
        }
        return hits;
    }

    uint64_t DescriptorAudit::staleWrites() const noexcept
    {
        std::lock_guard lock(mutex_);
        return stale_writes_;
    }

    uint64_t DescriptorAudit::heldAtDestroy() const noexcept
    {
        std::lock_guard lock(mutex_);
        return held_at_destroy_;
    }

    uint64_t DescriptorAudit::leakedViews() const noexcept
    {
        std::lock_guard lock(mutex_);
        return leaked_views_;
    }

    void DescriptorAudit::report(const std::string& what, bool with_stack)
    {
        uint64_t n = 0;
        {
            std::lock_guard lock(mutex_);
            n = ++reports_;
        }
        if (n > kReports)
        {
            if ((n & (n - 1)) == 0)
            {
                AME_LOG_ERROR("d3d12_xs", "descriptor audit: %llu reports so far", static_cast<unsigned long long>(n));
            }
            return;
        }
        AME_LOG_ERROR("d3d12_xs", "descriptor audit: %s", what.c_str());
        if (!with_stack || n > kReportsWithStack)
        {
            return;
        }
        std::array<void*, 24> pcs{};
        const int count = ::backtrace(pcs.data(), static_cast<int>(pcs.size()));
        char where[256];
        // Frame 0 is this function.
        for (int i = 1; i < count; ++i)
        {
            // A return address resolves inside its call instruction one byte back.
            platform::describeHostAddress(reinterpret_cast<uint64_t>(pcs[i]) - 1, where, sizeof(where));
            AME_LOG_ERROR("d3d12_xs", "  #%d %s", i - 1, where);
        }
    }
} // namespace ame::xbox::d3d12
