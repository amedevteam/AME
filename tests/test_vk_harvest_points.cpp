// Guest-write harvests serve translations by harvest point. A translation needs a harvest that started after the
// point its work was submitted at (ExecuteCommandLists), so translations of work submitted before one harvest share
// it however late their queues get to them, and a write made before a point is always seen by work submitted at it.
// A memory wait that passes on a value guest memory held (a CPU write, not a known queue's) raises the need to the
// translation's own start, and resolveMemoryWait() reports which kind of pass it was. Needs uffd_wp write tracking;
// skips (77) without it or without a usable Vulkan device.

#include "check.hpp"
#include "common/config.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/memory_wait.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace ame;
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr uint64_t kPage = 4096;
    constexpr uint64_t kBytes = 4ull << 20;
    constexpr uint64_t kWatchBytes = 1ull << 20;

    struct Fixture
    {
        VkImageCache& images;
        platform::WriteTracker& tracker;
        uint8_t* guest;
        platform::WriteTracker::WatchId watch;

        void write(uint64_t page) { guest[page * kPage] ^= 1; }
        // A translation on this thread that needs `point` (0: its own start) and takes its harvest.
        void translate(uint64_t point)
        {
            images.nextSubmission(point);
            images.harvestForTranslation();
        }
    };

    // Work submitted before a harvest started is served by it, whenever it is translated.
    bool submittedTogetherShareOneHarvest(Fixture& f)
    {
        f.translate(0);
        (void)f.tracker.takePending(f.watch);
        f.write(1);
        const uint64_t first = f.images.harvestPoint();
        const uint64_t second = f.images.harvestPoint();
        const uint64_t scans = f.images.harvestScans();
        f.translate(first);
        CHECK(f.images.harvestScans() == scans + 1);
        CHECK(f.tracker.takePending(f.watch));
        // Its translation starts after the harvest; the write before its submission was seen.
        f.translate(second);
        CHECK(f.images.harvestScans() == scans + 1);
        CHECK(!f.tracker.isPending(f.watch));
        return true;
    }

    // Work submitted after a harvest started needs a new one, which sees the writes made before the submission.
    bool laterSubmissionHarvestsAgain(Fixture& f)
    {
        f.translate(0);
        (void)f.tracker.takePending(f.watch);
        const uint64_t scans = f.images.harvestScans();
        f.write(2);
        const uint64_t point = f.images.harvestPoint();
        // Another queue's translation, which needs its own start (after the point), takes it.
        std::thread other([&] { f.translate(0); });
        other.join();
        CHECK(f.images.harvestScans() == scans + 1);
        CHECK(f.tracker.takePending(f.watch));
        f.translate(point);
        CHECK(f.images.harvestScans() == scans + 1);
        return true;
    }

    // A translation of work submitted before a write does not need it, until a memory wait it finds passing on guest
    // memory raises the need to the translation's start.
    bool memoryPassRaisesTheNeed(Fixture& f)
    {
        const uint64_t submitted = f.images.harvestPoint();
        f.translate(submitted);
        (void)f.tracker.takePending(f.watch);
        f.write(3);
        const uint64_t scans = f.images.harvestScans();
        f.translate(submitted);
        CHECK(f.images.harvestScans() == scans);
        CHECK(!f.tracker.isPending(f.watch));
        f.images.harvestSinceTranslationStart();
        CHECK(f.images.harvestScans() == scans + 1);
        CHECK(f.tracker.takePending(f.watch));
        f.images.harvestSinceTranslationStart();
        CHECK(f.images.harvestScans() == scans + 1);
        return true;
    }

    // A pass on a value guest memory holds is reported as such; one on the queue's own earlier GPU write is not.
    bool waitPassKinds(VkBackend& vk)
    {
        static uint64_t word = 5;
        const uint64_t vq = allocateVirtualQueueId();
        const MemoryWait w{.va = reinterpret_cast<uint64_t>(&word), .bytes = 8, .func = 7, .reference = 5};
        const WaitResolution from_memory = resolveMemoryWait(vk, vq, vk.universalQueue(), w);
        CHECK(from_memory.action == WaitResolution::Action::pass);
        CHECK(from_memory.memory_passed);

        const uint64_t entry = noteSnapshottedWrite(vq, w.va, 9);
        noteTranslatedWrite(entry, w.va, true);
        const MemoryWait later{.va = w.va, .bytes = 8, .func = 7, .reference = 9};
        const WaitResolution own_write = resolveMemoryWait(vk, vq, vk.universalQueue(), later);
        CHECK(own_write.action == WaitResolution::Action::pass);
        CHECK(!own_write.memory_passed);
        return true;
    }
} // namespace

int main()
{
    auto& tracker = platform::WriteTracker::instance();
    if (tracker.mode() != platform::WriteTracking::uffd_wp)
    {
        std::printf("[SKIP] needs uffd_wp write tracking\n");
        return kSkip;
    }
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    VkImageCache images(*vk);

    const platform::VmSectionHandle section = platform::vmSectionCreate(kBytes);
    auto* guest = static_cast<uint8_t*>(platform::vmMapView(
        section, 0, kBytes, nullptr, platform::VmPlacement::anywhere, platform::VmProt::read | platform::VmProt::write));
    if (section == platform::kInvalidVmSection || !guest)
    {
        std::printf("[SKIP] cannot map guest memory\n");
        return kSkip;
    }
    for (uint64_t off = 0; off < kBytes; off += kPage)
    {
        guest[off] = 1;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(guest);
    tracker.registerRegion(base, kBytes);
    const std::vector<platform::WriteRange> ranges{{base, kWatchBytes}};
    const platform::WriteTracker::WatchId watch = tracker.watch(ranges);
    if (watch == 0)
    {
        std::fprintf(stderr, "[FAIL] cannot watch guest memory\n");
        return 1;
    }

    Fixture f{images, tracker, guest, watch};
    submittedTogetherShareOneHarvest(f);
    laterSubmissionHarvestsAgain(f);
    memoryPassRaisesTheNeed(f);
    waitPassKinds(*vk);

    tracker.unwatch(watch);
    if (g_failures == 0)
    {
        std::printf("vk_harvest_points: ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}
