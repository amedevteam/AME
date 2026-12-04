#pragma once

#include "nt/nt_types.hpp"
#include "platform/host_vm.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <shared_mutex>
#include <vector>

namespace ame::nt
{
    class MemorySpace
    {
      public:
        MemorySpace() = default;
        ~MemorySpace();

        MemorySpace(const MemorySpace&) = delete;
        MemorySpace& operator=(const MemorySpace&) = delete;

        Ntstatus allocate(uint64_t& base_address, uint64_t& region_size, uint32_t alloc_type, uint32_t protect);
        // NtAllocateVirtualMemoryEx MEM_ADDRESS_REQUIREMENTS: a fresh reservation inside [lowest, highest]
        // (0 = unbounded) aligned to `alignment` (0 = 64 KiB).
        Ntstatus allocateConstrained(uint64_t& base_address, uint64_t& region_size, uint32_t alloc_type,
                                      uint32_t protect, uint64_t lowest, uint64_t highest, uint64_t alignment);
        Ntstatus free(uint64_t& base_address, uint64_t& region_size, uint32_t free_type);
        Ntstatus protect(uint64_t& base_address, uint64_t& region_size, uint32_t new_protect, uint32_t& old_protect);
        Ntstatus query(uint64_t address, MemoryBasicInformation& out_info) const;
        // Contiguous committed, non-NOACCESS, non-MEM_IMAGE bytes starting at `address`, clamped to `max_bytes`.
        // Bounded to [address, address + max_bytes) so large reservations never trigger full-VAD scans.
        uint64_t queryCommittedDataSpan(uint64_t address, uint64_t max_bytes) const noexcept;
        // The reservation (VAD) holding `address`, unless it is an image: false when there is none.
        bool allocationRange(uint64_t address, uint64_t& base, uint64_t& size) const noexcept;

        // Maps [offset, offset + size) of a host shared-memory object as a MEM_MAPPED/MEM_IMAGE view.
        // `commit` selects whether the view starts committed (SEC_COMMIT) or reserved (SEC_RESERVE);
        // `copy_on_write` maps PAGE_WRITECOPY views privately.
        Ntstatus mapShared(platform::VmSectionHandle section, uint64_t offset, uint64_t& base_address,
                            uint64_t size, bool commit, uint32_t protect, uint32_t mem_type,
                            bool copy_on_write = false);
        // Releases the whole allocation containing `address` regardless of its type (section views).
        Ntstatus unmapView(uint64_t address, uint64_t& out_base, uint64_t& out_size);
        // Re-tags the allocation starting at `base` (e.g. MEM_IMAGE for image views built from private memory).
        bool setRegionType(uint64_t base, uint32_t mem_type);

        static platform::VmProt ntToHostProt(uint32_t nt_prot) noexcept;

      private:
        struct Vad
        {
            uint64_t base{};
            uint64_t size{};
            uint32_t initial_protect{};
            uint32_t type{kMemPrivate};
            bool shared{false};
            bool uniform{true};
            uint32_t uniform_state{kMemReserve};
            uint32_t uniform_protect{kPageNoAccess};
            std::vector<uint32_t> page_protects{};
            std::vector<uint32_t> page_states{};
        };

        static void releaseHostLocked(const Vad& region) noexcept;
        Ntstatus finishReservationLocked(void* mapped, uint64_t size, bool commit, uint32_t protect,
                                           uint64_t& base_address, uint64_t& region_size);

        mutable std::shared_mutex mutex_{};
        std::map<uint64_t, Vad> vads_{};
    };
} // namespace ame::nt
