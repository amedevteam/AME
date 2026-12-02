// XCRDAPI.dll: Xbox DirectStorage. Requests run synchronously on submit through zlib, BCPack and swizzle.

#include "xbox/dstorage.hpp"
#include "xbox/dstorage_bcpack.hpp"

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include "common/byte_writer.hpp"
#include "nt/vfs.hpp"
#include "platform/host_file.hpp"
#include "platform/host_write_tracker.hpp"

#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ame::xbox
{
    namespace
    {
        // dstorageerr.h
        constexpr Hresult kHrDsInvalidQueueCapacity = static_cast<Hresult>(0x89240003);
        constexpr Hresult kHrDsEndOfFile = static_cast<Hresult>(0x89240007);
        constexpr Hresult kHrDsRequestTooLarge = static_cast<Hresult>(0x89240008);
        constexpr Hresult kHrDsAccessViolation = static_cast<Hresult>(0x89240009);
        constexpr Hresult kHrDsFileNotOpen = static_cast<Hresult>(0x8924000B);
        constexpr Hresult kHrDsReservedFields = static_cast<Hresult>(0x8924000C);
        constexpr Hresult kHrDsInvalidBcpackMode = static_cast<Hresult>(0x8924000D);
        constexpr Hresult kHrDsInvalidSwizzleMode = static_cast<Hresult>(0x8924000E);
        constexpr Hresult kHrDsInvalidDestinationSize = static_cast<Hresult>(0x8924000F);
        constexpr Hresult kHrDsInvalidQueuePriority = static_cast<Hresult>(0x89240013);
        constexpr Hresult kHrDsIndexBound = static_cast<Hresult>(0x89240015);
        constexpr Hresult kHrDsInvalidFileHandle = static_cast<Hresult>(0x89240017);
        constexpr Hresult kHrDsInvalidSourceType = static_cast<Hresult>(0x8924001B);
        constexpr Hresult kHrDsInvalidIntermediateSize = static_cast<Hresult>(0x8924001C);
        constexpr Hresult kHrDsStagingBufferLocked = static_cast<Hresult>(0x8924001F);
        constexpr Hresult kHrDsInvalidStagingBufferSize = static_cast<Hresult>(0x89240020);
        constexpr Hresult kHrDsInvalidFence = static_cast<Hresult>(0x89240022);
        constexpr Hresult kHrDsInvalidStatusArray = static_cast<Hresult>(0x89240023);
        constexpr Hresult kHrDsInvalidMemoryQueuePriority = static_cast<Hresult>(0x89240024);
        constexpr Hresult kHrDsZlibBadHeader = static_cast<Hresult>(0x89240031);
        constexpr Hresult kHrDsZlibBadData = static_cast<Hresult>(0x89240032);
        constexpr Hresult kHrDsZlibParityFail = static_cast<Hresult>(0x89240033);
        constexpr Hresult kHrDsBcpackBadData = static_cast<Hresult>(0x89240035);
        constexpr Hresult kHrDsInvalidSwizzleAlignment = static_cast<Hresult>(0x8924003A);

        constexpr uint32_t kMaxDestinationSize = 0x2000000; // DSTORAGE_MAX_DESTINATION_SIZE
        // Requests above 32 MiB are allowed up to 1 GiB of combined source + destination memory (dstorage_xs.h,
        // DSTORAGE_REQUEST::DestinationSize).
        constexpr uint64_t kMaxLargeRequestBytes = 1ULL << 30;
        constexpr uint16_t kMinQueueCapacity = 0x80;
        constexpr uint16_t kMaxQueueCapacity = 0x2000;

        // DSTORAGE_REQUEST_OPTIONS bit layout (low to high): ZlibDecompress:1, BcpackMode:4, SwizzleMode:16,
        // DestinationIsPhysicalPages:1, SourceType:1, SourceIsPhysicalPages:1, Reserved:40.
        constexpr uint64_t kOptZlib = 1ULL << 0;
        constexpr unsigned kOptBcpackShift = 1;
        constexpr uint64_t kOptBcpackMask = 0xFULL << kOptBcpackShift;
        constexpr unsigned kOptSwizzleShift = 5;
        constexpr uint64_t kOptSwizzleMask = 0xFFFFULL << kOptSwizzleShift;
        constexpr uint64_t kOptDestPhysical = 1ULL << 21;
        constexpr uint64_t kOptSourceMemory = 1ULL << 22;
        constexpr uint64_t kOptSourcePhysical = 1ULL << 23;
        constexpr uint64_t kOptReservedMask = ~((1ULL << 24) - 1);
        constexpr uint64_t kBcpackModeBc7 = 7;      // DSTORAGE_BCPACK_MODE_BC7, the last valid mode
        constexpr uint64_t kSwizzleModeMax = 5;     // DSTORAGE_SWIZZLE_MODE_MAX
        constexpr uint64_t kQueueOptAutoSubmitDisabled = 1; // DSTORAGE_QUEUE_OPTIONS::AutoSubmitDisabled

        // DSTORAGE_PRIORITY and DSTORAGE_REQUEST_SOURCE_TYPE
        constexpr int8_t kPriorityLow = -1;
        constexpr int8_t kPriorityRealtime = 2;
        constexpr uint64_t kSourceFile = 0;
        constexpr uint64_t kSourceMemory = 1;

        // DSTORAGE_COMMAND_TYPE
        enum class CommandType : int32_t
        {
            none = -1,
            request = 0,
            status = 1,
            signal = 2,
            event = 3,
        };

        constexpr Guid kIidUnknown{0x00000000, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
        constexpr Guid kIidFactoryX{0xfb3b54ac, 0xbf82, 0x463a, {0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d}};
        constexpr Guid kIidFactoryX1{0xc74c2a5b, 0x1e43, 0x46a5, {0xa2, 0x24, 0x91, 0x16, 0x35, 0x8e, 0x11, 0x18}};
        constexpr Guid kIidFactoryX2{0x62959d11, 0xd45f, 0x4884, {0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae}};
        constexpr Guid kIidFileX{0x43704f9f, 0x27c6, 0x4a9f, {0x88, 0x15, 0xd1, 0x65, 0x27, 0x89, 0x4d, 0xf4}};
        constexpr Guid kIidStatusArrayX{0xcd66d752, 0x2786, 0x44f7, {0x90, 0x70, 0xe2, 0xa6, 0xfd, 0xad, 0x3f, 0x1b}};
        constexpr Guid kIidQueueX{0xa3f6649a, 0x8c2c, 0x4b3a, {0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc}};
        constexpr Guid kIidQueueX1{0x3c02cb0c, 0xc050, 0x4195, {0x99, 0xa1, 0xa1, 0xce, 0x94, 0xba, 0x33, 0xc5}};
        constexpr Guid kIidQueueX2{0x3af5c948, 0x6297, 0x426c, {0xbf, 0xfc, 0x8f, 0x18, 0x95, 0x9f, 0xb8, 0x7b}};

        // Interfaces each object answers QueryInterface for (its IID chain down to IUnknown).
        constexpr Guid kFactoryIids[] = {kIidUnknown, kIidFactoryX, kIidFactoryX1, kIidFactoryX2};
        constexpr Guid kFileIids[] = {kIidUnknown, kIidFileX};
        constexpr Guid kStatusArrayIids[] = {kIidUnknown, kIidStatusArrayX};
        constexpr Guid kQueueIids[] = {kIidUnknown, kIidQueueX, kIidQueueX1, kIidQueueX2};

        template <size_t N>
        bool iidIn(const Guid (&list)[N], const Guid& iid) noexcept
        {
            return std::find(std::begin(list), std::end(list), iid) != std::end(list);
        }

        // Creation methods take the requested interface; a null REFIID (which real code never passes) is accepted
        // as the object's primary interface.
        template <size_t N>
        bool riidOk(const Guid (&list)[N], const Guid* riid) noexcept
        {
            return !riid || iidIn(list, *riid);
        }

        // DSTORAGE_REQUEST (dstorage_xs.h, pack 16 = natural alignment). The two unions are flattened: the
        // destination word is Destination or DestinationPageArray, the source words are File+FileOffset,
        // Source, or SourcePageArray+SourcePageOffset depending on the options.
        struct DstorageRequest
        {
            uint64_t options;
            uint64_t destination;
            uint16_t destination_page_offset;
            uint8_t pad0[6];
            uint32_t destination_size;
            uint32_t pad1;
            uint64_t source;
            uint64_t source_offset;
            uint32_t source_size;
            uint32_t intermediate_size;
            uint64_t cancellation_tag;
            const char* name;
        };
        static_assert(sizeof(DstorageRequest) == 72);
        static_assert(offsetof(DstorageRequest, destination_size) == 24);
        static_assert(offsetof(DstorageRequest, source) == 32);
        static_assert(offsetof(DstorageRequest, source_size) == 48);
        static_assert(offsetof(DstorageRequest, cancellation_tag) == 56);
        static_assert(offsetof(DstorageRequest, name) == 64);

        // DSTORAGE_QUEUE_DESC / DSTORAGE_QUEUE_DESC1 / DSTORAGE_QUEUE_INFO / DSTORAGE_QUEUE_INFO1
        struct DstorageQueueDesc
        {
            uint64_t source_type;
            uint16_t capacity;
            int8_t priority;
            const char* name;
        };
        static_assert(sizeof(DstorageQueueDesc) == 24);
        static_assert(offsetof(DstorageQueueDesc, name) == 16);

        struct DstorageQueueDesc1
        {
            uint64_t source_type;
            uint16_t capacity;
            int8_t priority;
            const char* name;
            uint64_t options; // bit 0: AutoSubmitDisabled
        };
        static_assert(sizeof(DstorageQueueDesc1) == 32);
        static_assert(offsetof(DstorageQueueDesc1, options) == 24);

        struct DstorageQueueInfo
        {
            DstorageQueueDesc desc;
            uint16_t empty_slot_count;
            uint16_t request_count_until_auto_submit;
        };
        static_assert(sizeof(DstorageQueueInfo) == 32);
        static_assert(offsetof(DstorageQueueInfo, empty_slot_count) == 24);

        struct DstorageQueueInfo1
        {
            DstorageQueueDesc1 desc;
            uint16_t empty_slot_count;
            uint16_t request_count_until_auto_submit;
        };
        static_assert(sizeof(DstorageQueueInfo1) == 40);
        static_assert(offsetof(DstorageQueueInfo1, empty_slot_count) == 32);

        // DSTORAGE_ERROR_RECORD and the members of its FirstFailure union.
        struct DstorageErrorRequest
        {
            uint64_t options;
            uint64_t destination;
            uint32_t destination_size;
            char16_t filename[260]; // MAX_PATH
            uint64_t file_offset;
            uint64_t source;
            uint32_t source_size;
            uint64_t cancellation_tag;
            char name[64]; // DSTORAGE_REQUEST_MAX_NAME
        };
        static_assert(sizeof(DstorageErrorRequest) == 640);
        static_assert(offsetof(DstorageErrorRequest, filename) == 20);
        static_assert(offsetof(DstorageErrorRequest, file_offset) == 544);
        static_assert(offsetof(DstorageErrorRequest, cancellation_tag) == 568);
        static_assert(offsetof(DstorageErrorRequest, name) == 576);

        struct DstorageErrorStatus
        {
            void* status_array;
            uint32_t index;
        };
        static_assert(sizeof(DstorageErrorStatus) == 16);

        struct DstorageErrorSignal
        {
            void* fence;
            uint64_t value;
        };
        static_assert(sizeof(DstorageErrorSignal) == 16);

        struct DstorageErrorEvent
        {
            void* handle;
        };

        struct DstorageErrorRecord
        {
            uint32_t failure_count;
            struct FailureInfo
            {
                Hresult hresult_value;
                CommandType type;
                union
                {
                    DstorageErrorRequest request;
                    DstorageErrorStatus status;
                    DstorageErrorSignal signal;
                    DstorageErrorEvent event;
                };
            } first_failure;
        };
        static_assert(sizeof(DstorageErrorRecord) == 656);
        static_assert(offsetof(DstorageErrorRecord, first_failure) == 8);
        static_assert(offsetof(DstorageErrorRecord::FailureInfo, request) == 8);

        // DSTORAGE_PRIORITY_STATS / DSTORAGE_STATS
        struct DstoragePriorityStats
        {
            uint32_t current_queue_count;
            uint32_t max_queue_count;
            uint32_t cumulative_queue_count;
            uint32_t total_status_count;
            uint32_t total_fence_count;
            uint32_t pending_request_count;
            uint32_t total_request_count;
            uint64_t total_request_source_byte_count;
            uint64_t total_request_destination_byte_count;
        };
        static_assert(sizeof(DstoragePriorityStats) == 48);

        struct DstorageStats
        {
            DstoragePriorityStats priority[4];
            uint8_t current_open_virtual_disk_count;
            uint8_t max_open_virtual_disk_count;
            uint32_t cumulative_open_virtual_disk_count;
            uint32_t pending_storage_request_count;
            uint32_t total_storage_request_count;
            uint32_t storage_retries;
            uint32_t storage_errors;
            uint32_t pending_decompression_request_count;
            uint32_t total_decompression_request_count;
            uint32_t decompression_errors;
            uint32_t staging_buffer_stall_count;
            uint32_t current_open_file_count;
            uint32_t max_open_file_count;
            uint32_t cumulative_open_file_count;
            uint32_t current_title_memory_usage_bytes;
            uint32_t max_title_memory_usage_bytes;
            uint32_t error_count;
        };
        static_assert(sizeof(DstorageStats) == 256);
        static_assert(offsetof(DstorageStats, cumulative_open_virtual_disk_count) == 196);

        struct PriorityCounters
        {
            std::atomic<uint32_t> current_queues{0};
            std::atomic<uint32_t> max_queues{0};
            std::atomic<uint32_t> cumulative_queues{0};
            std::atomic<uint32_t> statuses{0};
            std::atomic<uint32_t> fences{0};
            std::atomic<uint32_t> requests{0};
            std::atomic<uint64_t> source_bytes{0};
            std::atomic<uint64_t> destination_bytes{0};
        };

        struct StatsCounters
        {
            PriorityCounters priority[4]{}; // DSTORAGE_PRIORITY_LOW..REALTIME
            std::atomic<uint32_t> open_files{0};
            std::atomic<uint32_t> max_open_files{0};
            std::atomic<uint32_t> cumulative_files{0};
            std::atomic<uint32_t> storage_requests{0};
            std::atomic<uint32_t> decompressions{0};
            std::atomic<uint32_t> decompression_errors{0};
            std::atomic<uint32_t> errors{0};
            // Queue and file objects alive; SetStagingBufferSize is only allowed while there are none.
            std::atomic<uint32_t> live_objects{0};
        };

        StatsCounters& counters()
        {
            static StatsCounters c{};
            return c;
        }

        PriorityCounters& priorityStats(int8_t priority)
        {
            return counters().priority[static_cast<size_t>(std::clamp<int>(priority - kPriorityLow, 0, 3))];
        }

        void raiseMax(std::atomic<uint32_t>& max, uint32_t value)
        {
            uint32_t seen = max.load();
            while (seen < value && !max.compare_exchange_weak(seen, value))
            {
            }
        }

        // Refcounted COM objects. Guest code sees only the leading method-table pointer, so no C++ virtuals here
        // (a vptr would take that slot); `destroy` frees the concrete type. The first two words match HleObject
        // so the shared missing-slot logger names the area.
        struct DsObject
        {
            const uint64_t* vtable{};
            const char* area{};
            std::atomic<uint32_t> refs{1};
            void (*destroy)(DsObject* self){};
            const Guid* iids{};
            size_t iid_count{};
        };

        template <typename T>
        void destroyAs(DsObject* self)
        {
            delete static_cast<T*>(self);
        }

        uint32_t AME_WINABI ds_add_ref(DsObject* self)
        {
            return self->refs.fetch_add(1) + 1;
        }

        uint32_t AME_WINABI ds_release(DsObject* self)
        {
            const uint32_t left = self->refs.fetch_sub(1) - 1;
            if (left == 0)
            {
                self->destroy(self);
            }
            return left;
        }

        Hresult AME_WINABI ds_query_interface(DsObject* self, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!iid)
            {
                return kHrInvalidArg;
            }
            if (std::find(self->iids, self->iids + self->iid_count, *iid) == self->iids + self->iid_count)
            {
                return kHrNoInterface;
            }
            ds_add_ref(self);
            *out = self;
            return kHrOk;
        }

        template <size_t N>
        void setIids(DsObject& obj, const Guid (&list)[N])
        {
            obj.iids = list;
            obj.iid_count = N;
        }

        template <size_t N>
        std::array<uint64_t, N> makeDsVtable()
        {
            auto t = makeVtable<N>();
            t[0] = entryAddr<&ds_query_interface>();
            t[1] = entryAddr<&ds_add_ref>();
            t[2] = entryAddr<&ds_release>();
            return t;
        }

        struct DsFile final : DsObject
        {
            std::FILE* fp{nullptr};
            std::u16string path{};
            std::mutex mutex{};
            ~DsFile()
            {
                close();
                counters().live_objects.fetch_sub(1);
            }
            void close()
            {
                std::lock_guard lock(mutex);
                if (fp)
                {
                    std::fclose(fp);
                    fp = nullptr;
                    counters().open_files.fetch_sub(1);
                }
            }
        };

        void AME_WINABI file_close(DsFile* self)
        {
            self->close();
        }

        void* AME_WINABI file_get_handle(DsFile* /*self*/)
        {
            // The real method returns a GENERIC_READ handle for size queries. No NT handle backs the host file;
            // INVALID_HANDLE_VALUE makes such queries fail instead of hitting an unrelated handle.
            AME_LOG_WARN("XCRDAPI", "IDStorageFileX::GetHandle: no NT handle available");
            return reinterpret_cast<void*>(~uintptr_t{0});
        }

        const uint64_t* fileVtable()
        {
            static const auto t = [] {
                auto v = makeDsVtable<5>();
                v[3] = entryAddr<&file_close>();
                v[4] = entryAddr<&file_get_handle>();
                return v;
            }();
            return t.data();
        }

        struct DsStatusArray final : DsObject
        {
            struct Entry
            {
                std::atomic<bool> complete{false};
                std::atomic<Hresult> hr{kHrOk};
            };
            std::unique_ptr<Entry[]> entries{};
            uint32_t capacity{};
        };

        bool AME_WINABI status_is_complete(DsStatusArray* self, uint32_t index)
        {
            return index < self->capacity && self->entries[index].complete.load(std::memory_order_acquire);
        }

        Hresult AME_WINABI status_get_hresult(DsStatusArray* self, uint32_t index)
        {
            if (index >= self->capacity)
            {
                return kHrDsIndexBound;
            }
            if (!self->entries[index].complete.load(std::memory_order_acquire))
            {
                return kHrPending;
            }
            return self->entries[index].hr.load();
        }

        const uint64_t* statusVtable()
        {
            static const auto t = [] {
                auto v = makeDsVtable<5>();
                v[3] = entryAddr<&status_is_complete>();
                v[4] = entryAddr<&status_get_hresult>();
                return v;
            }();
            return t.data();
        }

        uint64_t kernelbaseExport(const char* name)
        {
            const auto& env = environment();
            return env.resolve_guest_export ? env.resolve_guest_export("kernelbase.dll", name) : 0;
        }

        // SetEvent, ResetEvent, CloseHandle: BOOL (HANDLE).
        bool callHandleFn(const char* name, void* handle)
        {
            using FnT = int32_t(AME_WINABI*)(void*);
            const uint64_t fn = kernelbaseExport(name);
            return fn && handle && callGuest(reinterpret_cast<FnT>(fn), handle) != 0;
        }

        // A manual-reset event, initially `signalled`; nullptr when kernelbase is not available.
        void* createEvent(bool signalled)
        {
            using FnT = void*(AME_WINABI*)(void* attributes, int32_t manual_reset, int32_t initial, const char16_t*);
            const uint64_t fn = kernelbaseExport("CreateEventW");
            return fn ? callGuest(reinterpret_cast<FnT>(fn), nullptr, 1, signalled ? 1 : 0, nullptr) : nullptr;
        }

        void* duplicateHandle(void* handle)
        {
            using FnT = int32_t(AME_WINABI*)(void* source_process, void* source, void* target_process, void** out,
                                              uint32_t access, int32_t inherit, uint32_t options);
            constexpr uint32_t kDuplicateSameAccess = 2;
            void* const current_process = reinterpret_cast<void*>(~uintptr_t{0});
            const uint64_t fn = kernelbaseExport("DuplicateHandle");
            void* out = nullptr;
            if (!fn || !callGuest(reinterpret_cast<FnT>(fn), current_process, handle, current_process, &out, 0u, 0,
                                   kDuplicateSameAccess))
            {
                return nullptr;
            }
            return out;
        }

        struct DsCommand
        {
            CommandType type{};
            DstorageRequest request{};
            DsStatusArray* status{};
            uint32_t index{};
            void* fence{}; // ID3D12Fence for signal commands, the event HANDLE for event commands
            uint64_t value{};
        };

        struct DsQueue final : DsObject
        {
            DstorageQueueDesc1 desc{};
            std::string name{};
            std::mutex mutex{};
            std::vector<DsCommand> pending{};
            bool closed{false};
            // Failures since the last RetrieveErrorRecord; the record keeps the first of them.
            uint32_t failure_count{0};
            DstorageErrorRecord first_failure{};
            // First request failure since the last status entry, which that entry reports.
            Hresult failures_since_status{kHrOk};
            // GetErrorEvent's event, created on the first call and set while failures are unretrieved.
            void* error_event{nullptr};

            ~DsQueue()
            {
                if (error_event)
                {
                    callHandleFn("CloseHandle", error_event);
                }
                for (auto& c : pending)
                {
                    if (c.type == CommandType::status && c.status)
                    {
                        ds_release(c.status);
                    }
                }
                priorityStats(desc.priority).current_queues.fetch_sub(1);
                counters().live_objects.fetch_sub(1);
            }
        };

        Hresult readSource(const DstorageRequest& r, std::vector<uint8_t>& out)
        {
            out.resize(r.source_size);
            if (r.options & kOptSourceMemory)
            {
                if (r.options & kOptSourcePhysical)
                {
                    return xmemCopyPhysical(reinterpret_cast<const uint64_t*>(r.source), r.source_offset & 0xFFFF,
                                              out.data(), out.size(), false)
                               ? kHrOk
                               : kHrDsAccessViolation;
                }
                if (r.source == 0)
                {
                    return kHrDsAccessViolation;
                }
                std::memcpy(out.data(), reinterpret_cast<const void*>(r.source), out.size());
                return kHrOk;
            }
            auto* file = reinterpret_cast<DsFile*>(r.source);
            if (!file || file->vtable != fileVtable())
            {
                return kHrDsInvalidFileHandle;
            }
            std::lock_guard lock(file->mutex);
            if (!file->fp)
            {
                return kHrDsFileNotOpen;
            }
            if (platform::hostFileSeek(file->fp, static_cast<int64_t>(r.source_offset), SEEK_SET) != 0)
            {
                return kHrDsEndOfFile;
            }
            const size_t got = std::fread(out.data(), 1, out.size(), file->fp);
            return got == out.size() ? kHrOk : kHrDsEndOfFile;
        }

        // The MDU's zlib stage takes RFC 1950 streams only (no gzip), and reports header, data and Adler-32 errors
        // apart.
        Hresult inflateInto(std::span<const uint8_t> src, std::span<uint8_t> dst)
        {
            if (src.size() < 2 || (src[0] & 0x0F) != 8 || (src[0] >> 4) > 7 || ((src[0] << 8) | src[1]) % 31 != 0 ||
                (src[1] & 0x20) != 0)
            {
                return kHrDsZlibBadHeader;
            }
            z_stream zs{};
            if (inflateInit(&zs) != Z_OK)
            {
                return kHrOutOfMemory;
            }
            zs.next_in = const_cast<Bytef*>(src.data());
            zs.avail_in = static_cast<uInt>(src.size());
            zs.next_out = dst.data();
            zs.avail_out = static_cast<uInt>(dst.size());
            const int rc = inflate(&zs, Z_FINISH);
            const uLong produced = zs.total_out;
            const bool bad_check = rc == Z_DATA_ERROR && zs.msg && std::strcmp(zs.msg, "incorrect data check") == 0;
            const bool output_full = zs.avail_out == 0;
            inflateEnd(&zs);
            if (rc == Z_STREAM_END)
            {
                return produced == dst.size() ? kHrOk : kHrDsInvalidDestinationSize;
            }
            if (bad_check)
            {
                return kHrDsZlibParityFail;
            }
            // Z_BUF_ERROR with the output full: the stream holds more data than the destination.
            return rc == Z_BUF_ERROR && output_full ? kHrDsInvalidDestinationSize : kHrDsZlibBadData;
        }

        // Argument checks done before any data moves (dstorageerr.h codes).
        Hresult validateRequest(const DstorageRequest& r, uint64_t queue_source_type)
        {
            if (r.options & kOptReservedMask)
            {
                return kHrDsReservedFields;
            }
            const uint64_t source_type = (r.options & kOptSourceMemory) ? kSourceMemory : kSourceFile;
            if (source_type != queue_source_type)
            {
                return kHrDsInvalidSourceType;
            }
            const uint64_t bcpack = (r.options & kOptBcpackMask) >> kOptBcpackShift;
            const uint64_t swizzle_mode = (r.options & kOptSwizzleMask) >> kOptSwizzleShift;
            if (bcpack > kBcpackModeBc7)
            {
                return kHrDsInvalidBcpackMode;
            }
            if (swizzle_mode >= kSwizzleModeMax)
            {
                return kHrDsInvalidSwizzleMode;
            }
            const uint64_t memory_bytes =
                uint64_t{r.destination_size} + (source_type == kSourceMemory ? uint64_t{r.source_size} : 0);
            if (r.destination_size > kMaxDestinationSize && memory_bytes > kMaxLargeRequestBytes)
            {
                return kHrDsRequestTooLarge;
            }
            const bool zlib = (r.options & kOptZlib) != 0;
            // IntermediateSize is the BCPack stream size between the two decoders, and zero otherwise.
            if (zlib && bcpack != 0)
            {
                if (r.intermediate_size <= r.source_size || r.intermediate_size >= r.destination_size)
                {
                    return kHrDsInvalidIntermediateSize;
                }
            }
            else if (r.intermediate_size != 0)
            {
                return kHrDsInvalidIntermediateSize;
            }
            const bool decompress = zlib || bcpack != 0;
            // Without decompression the destination is exactly the source; with it, strictly larger.
            if (decompress ? r.destination_size <= r.source_size : r.destination_size != r.source_size)
            {
                return kHrDsInvalidDestinationSize;
            }
            if (swizzle_mode != 0 &&
                r.destination_size % dstorage::swizzleGroupBytes(static_cast<uint32_t>(swizzle_mode)) != 0)
            {
                return kHrDsInvalidSwizzleAlignment;
            }
            return kHrOk;
        }

        // Per-options request counts for the log (the first request of each kind, a tally every 4096), and
        // AME_DSTORAGE_DUMP=<dir>: the source bytes of the first 64 compressed requests of each kind, as
        // <options>_<n>_<source size>_<intermediate size>_<destination size>.bin.
        void noteRequest(const DstorageRequest& r, std::span<const uint8_t> src)
        {
            static std::mutex mutex;
            static std::map<uint64_t, uint32_t> counts;
            static uint64_t total = 0;
            static const std::optional<std::filesystem::path> dump_dir = []() -> std::optional<std::filesystem::path> {
                const char* v = std::getenv("AME_DSTORAGE_DUMP");
                if (!v || !*v)
                {
                    return std::nullopt;
                }
                std::error_code ec;
                std::filesystem::create_directories(v, ec);
                return std::filesystem::path(v);
            }();
            std::lock_guard lock(mutex);
            const uint32_t n = counts[r.options]++;
            if (n == 0)
            {
                AME_LOG_INFO("XCRDAPI", "First request with options 0x%llX (source %u, destination %u bytes)%s%s",
                             static_cast<unsigned long long>(r.options), r.source_size, r.destination_size,
                             r.name ? ": " : "", r.name ? r.name : "");
            }
            if (++total % 4096 == 0)
            {
                std::string tally;
                for (const auto& [options, count] : counts)
                {
                    char item[48];
                    std::snprintf(item, sizeof(item), " 0x%llX:%u", static_cast<unsigned long long>(options), count);
                    tally += item;
                }
                AME_LOG_INFO("XCRDAPI", "%llu requests by options:%s", static_cast<unsigned long long>(total),
                             tally.c_str());
            }
            const bool compressed = (r.options & (kOptZlib | kOptBcpackMask)) != 0;
            if (dump_dir && compressed && n < 64)
            {
                char name[96];
                std::snprintf(name, sizeof(name), "%06llX_%02u_%u_%u_%u.bin",
                              static_cast<unsigned long long>(r.options), n, r.source_size, r.intermediate_size,
                              r.destination_size);
                if (std::FILE* f = std::fopen((*dump_dir / name).string().c_str(), "wb"))
                {
                    std::fwrite(src.data(), 1, src.size(), f);
                    std::fclose(f);
                }
            }
        }

        Hresult executeRequest(const DstorageRequest& r, const DsQueue& q)
        {
            counters().storage_requests.fetch_add(1);
            auto& prio = priorityStats(q.desc.priority);
            prio.requests.fetch_add(1);
            prio.source_bytes.fetch_add(r.source_size);
            prio.destination_bytes.fetch_add(r.destination_size);
            if (const Hresult hr = validateRequest(r, q.desc.source_type); hrFailed(hr))
            {
                return hr;
            }
            const bool zlib = (r.options & kOptZlib) != 0;
            const auto bcpack = static_cast<uint32_t>((r.options & kOptBcpackMask) >> kOptBcpackShift);
            const auto swizzle_mode = static_cast<uint32_t>((r.options & kOptSwizzleMask) >> kOptSwizzleShift);
            std::vector<uint8_t> src;
            if (const Hresult hr = readSource(r, src); hrFailed(hr))
            {
                return hr;
            }
            noteRequest(r, src);

            // The last stage writes into title memory directly; physical pages take a staged copy.
            std::vector<uint8_t> staged;
            const bool to_physical = (r.options & kOptDestPhysical) != 0;
            std::span<uint8_t> dst;
            if (to_physical)
            {
                staged.resize(r.destination_size);
                dst = staged;
            }
            else
            {
                if (r.destination == 0)
                {
                    return kHrDsAccessViolation;
                }
                dst = {reinterpret_cast<uint8_t*>(r.destination), r.destination_size};
            }

            std::span<const uint8_t> data = src;
            std::vector<uint8_t> inflated;
            std::vector<uint8_t> unpacked;
            if (zlib || bcpack != 0)
            {
                counters().decompressions.fetch_add(1);
            }
            if (zlib)
            {
                std::span<uint8_t> out = dst;
                if (bcpack != 0 || swizzle_mode != 0)
                {
                    inflated.resize(bcpack != 0 ? r.intermediate_size : r.destination_size);
                    out = inflated;
                }
                if (const Hresult hr = inflateInto(data, out); hrFailed(hr))
                {
                    counters().decompression_errors.fetch_add(1);
                    return hr;
                }
                data = out;
            }
            if (bcpack != 0)
            {
                std::span<uint8_t> out = dst;
                if (swizzle_mode != 0)
                {
                    unpacked.resize(r.destination_size);
                    out = unpacked;
                }
                if (const Hresult hr = dstorage::bcpackDecompress(bcpack, data, out); hrFailed(hr))
                {
                    counters().decompression_errors.fetch_add(1);
                    return hr == kHrNotImpl ? hr : kHrDsBcpackBadData;
                }
                data = out;
            }
            if (swizzle_mode != 0)
            {
                dstorage::swizzle(swizzle_mode, data, dst);
            }
            else if (!zlib && bcpack == 0)
            {
                std::memcpy(dst.data(), data.data(), data.size());
            }
            if (to_physical)
            {
                if (!xmemCopyPhysical(reinterpret_cast<const uint64_t*>(r.destination), r.destination_page_offset,
                                      staged.data(), staged.size(), true))
                {
                    return kHrDsAccessViolation;
                }
            }
            else
            {
                // Virtual destinations hold data the title fixes up with the CPU afterwards (RAGE's virtual
                // resource chunks), so they stay write-protected: only physical-page loads (texture chunks) are
                // the loader's alone (xmemCopyPhysical).
                std::vector<platform::WriteRange> written{{r.destination, r.destination_size}};
                std::vector<XmemRange> aliases;
                xmemPageAliases(r.destination, r.destination_size, aliases);
                for (const XmemRange& a : aliases)
                {
                    written.push_back({a.va, a.size});
                }
                platform::WriteTracker::instance().markWritten(written);
            }
            return kHrOk;
        }

        // Counts a failed command; the error record keeps the first one since the last RetrieveErrorRecord.
        void recordFailureLocked(DsQueue& q, const DsCommand& c, Hresult hr)
        {
            counters().errors.fetch_add(1);
            if (q.failure_count++ != 0)
            {
                return;
            }
            DstorageErrorRecord rec{};
            rec.first_failure.hresult_value = hr;
            rec.first_failure.type = c.type;
            switch (c.type)
            {
            case CommandType::request: {
                const DstorageRequest& r = c.request;
                auto& req = rec.first_failure.request;
                req.options = r.options;
                req.destination = r.destination;
                req.destination_size = r.destination_size;
                req.source_size = r.source_size;
                req.cancellation_tag = r.cancellation_tag;
                if (r.options & kOptSourceMemory)
                {
                    req.source = r.source;
                }
                else
                {
                    req.file_offset = r.source_offset;
                    if (auto* file = reinterpret_cast<DsFile*>(r.source); file && file->vtable == fileVtable())
                    {
                        const size_t n = std::min<size_t>(file->path.size(), std::size(req.filename) - 1);
                        std::copy_n(file->path.data(), n, req.filename);
                    }
                }
                if (r.name)
                {
                    std::strncpy(req.name, r.name, sizeof(req.name) - 1);
                }
                break;
            }
            case CommandType::status: rec.first_failure.status = {.status_array = c.status, .index = c.index}; break;
            case CommandType::signal: rec.first_failure.signal = {.fence = c.fence, .value = c.value}; break;
            case CommandType::event: rec.first_failure.event = {.handle = c.fence}; break;
            case CommandType::none: break;
            }
            q.first_failure = rec;
            if (q.error_event)
            {
                callHandleFn("SetEvent", q.error_event);
            }
            const char* name = c.type == CommandType::request ? c.request.name : nullptr;
            AME_LOG_WARN("XCRDAPI", "DStorage command %d failed (0x%08X)%s%s", static_cast<int>(c.type),
                         static_cast<uint32_t>(hr), name ? ": " : "", name ? name : "");
        }

        void signalFence(void* fence, uint64_t value)
        {
            // An Xbox ID3D12Fence (d3d12_xs.h) starts with a D3D12Fence_Function_Table pointer: GraphicsUnknown (3)
            // + D3D12Object (4) + D3D12DeviceChild::GetDevice + GetCompletedValue + SetEventOnCompletion put Signal
            // at index 10.
            using SignalFn = Hresult(AME_WINABI*)(void*, uint64_t);
            const auto* table = *static_cast<const uint64_t* const*>(fence);
            callGuest(reinterpret_cast<SignalFn>(table[10]), fence, value);
        }

        void flushQueue(DsQueue& q)
        {
            std::vector<DsCommand> work;
            {
                std::lock_guard lock(q.mutex);
                work.swap(q.pending);
            }
            for (auto& c : work)
            {
                switch (c.type)
                {
                case CommandType::request: {
                    const Hresult hr = executeRequest(c.request, q);
                    if (hrFailed(hr))
                    {
                        std::lock_guard lock(q.mutex);
                        recordFailureLocked(q, c, hr);
                        if (!hrFailed(q.failures_since_status))
                        {
                            q.failures_since_status = hr;
                        }
                    }
                    break;
                }
                case CommandType::status: {
                    Hresult hr = kHrOk;
                    {
                        std::lock_guard lock(q.mutex);
                        hr = std::exchange(q.failures_since_status, kHrOk);
                    }
                    auto& e = c.status->entries[c.index];
                    e.hr.store(hr);
                    e.complete.store(true, std::memory_order_release);
                    ds_release(c.status);
                    break;
                }
                case CommandType::signal: signalFence(c.fence, c.value); break;
                case CommandType::event:
                    if (!callHandleFn("SetEvent", c.fence))
                    {
                        std::lock_guard lock(q.mutex);
                        recordFailureLocked(q, c, kHrHandle);
                    }
                    break;
                case CommandType::none: break;
                }
            }
        }

        void enqueue(DsQueue& q, DsCommand cmd)
        {
            bool auto_submit = false;
            {
                std::lock_guard lock(q.mutex);
                if (q.closed)
                {
                    // A closed queue completes nothing, including commands enqueued after Close.
                    if (cmd.type == CommandType::status && cmd.status)
                    {
                        ds_release(cmd.status);
                    }
                    return;
                }
                q.pending.push_back(std::move(cmd));
                auto_submit = (q.desc.options & kQueueOptAutoSubmitDisabled) == 0 &&
                              q.pending.size() >= q.desc.capacity / 2u;
            }
            if (auto_submit)
            {
                flushQueue(q);
            }
        }

        // A command rejected at enqueue time is reported through the error record like a failed command.
        void reject(DsQueue& q, const DsCommand& c, Hresult hr)
        {
            std::lock_guard lock(q.mutex);
            if (!q.closed)
            {
                recordFailureLocked(q, c, hr);
            }
        }

        void AME_WINABI queue_enqueue_request(DsQueue* self, const DstorageRequest* request)
        {
            if (!request)
            {
                return;
            }
            enqueue(*self, DsCommand{.type = CommandType::request, .request = *request});
        }

        void AME_WINABI queue_enqueue_status(DsQueue* self, DsStatusArray* status, uint32_t index)
        {
            const DsCommand cmd{.type = CommandType::status, .status = status, .index = index};
            if (!status || status->vtable != statusVtable())
            {
                reject(*self, cmd, kHrDsInvalidStatusArray);
                return;
            }
            if (index >= status->capacity)
            {
                reject(*self, cmd, kHrDsIndexBound);
                return;
            }
            priorityStats(self->desc.priority).statuses.fetch_add(1);
            status->entries[index].complete.store(false);
            ds_add_ref(status);
            enqueue(*self, cmd);
        }

        void AME_WINABI queue_enqueue_signal(DsQueue* self, void* fence, uint64_t value)
        {
            const DsCommand cmd{.type = CommandType::signal, .fence = fence, .value = value};
            if (!fence)
            {
                reject(*self, cmd, kHrDsInvalidFence);
                return;
            }
            priorityStats(self->desc.priority).fences.fetch_add(1);
            enqueue(*self, cmd);
        }

        void AME_WINABI queue_submit(DsQueue* self)
        {
            flushQueue(*self);
        }

        void AME_WINABI queue_cancel_requests_with_tag(DsQueue* self, uint64_t mask, uint64_t value)
        {
            // Matching requests not yet submitted are dropped. A cancelled request is not a failure for status
            // entries or the error record.
            std::lock_guard lock(self->mutex);
            std::erase_if(self->pending, [&](const DsCommand& c) {
                return c.type == CommandType::request && (c.request.cancellation_tag & mask) == value;
            });
        }

        void AME_WINABI queue_close(DsQueue* self)
        {
            flushQueue(*self);
            std::lock_guard lock(self->mutex);
            self->closed = true;
        }

        // Each call returns a handle of its own (the title closes it), all for the queue's one event.
        void* AME_WINABI queue_get_error_event(DsQueue* self)
        {
            std::lock_guard lock(self->mutex);
            if (!self->error_event)
            {
                self->error_event = createEvent(self->failure_count != 0);
                if (!self->error_event)
                {
                    AME_LOG_WARN("XCRDAPI", "IDStorageQueueX::GetErrorEvent: kernelbase!CreateEventW unavailable");
                    return nullptr;
                }
            }
            return duplicateHandle(self->error_event);
        }

        void AME_WINABI queue_retrieve_error_record(DsQueue* self, DstorageErrorRecord* record)
        {
            DstorageErrorRecord value{};
            {
                std::lock_guard lock(self->mutex);
                if (self->failure_count == 0)
                {
                    value.first_failure.type = CommandType::none;
                }
                else
                {
                    value = self->first_failure;
                    value.failure_count = self->failure_count;
                }
                // The record covers failures since the previous call, so a repeat call without new failures
                // reports DSTORAGE_COMMAND_TYPE_NONE.
                self->failure_count = 0;
                self->first_failure = {};
                if (self->error_event)
                {
                    callHandleFn("ResetEvent", self->error_event);
                }
            }
            (void)copyStructOut(record, sizeof(*record), value);
        }

        DstorageQueueInfo1 queueInfo(DsQueue& q)
        {
            std::lock_guard lock(q.mutex);
            // One slot is reserved to tell a full queue from an empty one: an empty queue has capacity - 1.
            const auto usable = static_cast<uint16_t>(q.desc.capacity - 1u);
            const auto used = static_cast<uint16_t>(std::min<size_t>(q.pending.size(), usable));
            const auto half = static_cast<uint16_t>(q.desc.capacity / 2u);
            return DstorageQueueInfo1{
                .desc = q.desc,
                .empty_slot_count = static_cast<uint16_t>(usable - used),
                .request_count_until_auto_submit = static_cast<uint16_t>(used < half ? half - used : 0),
            };
        }

        void AME_WINABI queue_query(DsQueue* self, DstorageQueueInfo* info)
        {
            const auto i1 = queueInfo(*self);
            const DstorageQueueInfo value{
                .desc = {.source_type = i1.desc.source_type,
                         .capacity = i1.desc.capacity,
                         .priority = i1.desc.priority,
                         .name = i1.desc.name},
                .empty_slot_count = i1.empty_slot_count,
                .request_count_until_auto_submit = i1.request_count_until_auto_submit,
            };
            (void)copyStructOut(info, sizeof(*info), value);
        }

        void AME_WINABI queue_enqueue_set_event(DsQueue* self, void* handle)
        {
            enqueue(*self, DsCommand{.type = CommandType::event, .fence = handle});
        }

        void AME_WINABI queue_query1(DsQueue* self, DstorageQueueInfo1* info)
        {
            (void)copyStructOut(info, sizeof(*info), queueInfo(*self));
        }

        const uint64_t* queueVtable()
        {
            static const auto t = [] {
                auto v = makeDsVtable<14>();
                v[3] = entryAddr<&queue_enqueue_request>();
                v[4] = entryAddr<&queue_enqueue_status>();
                v[5] = entryAddr<&queue_enqueue_signal>();
                v[6] = entryAddr<&queue_submit>();
                v[7] = entryAddr<&queue_cancel_requests_with_tag>();
                v[8] = entryAddr<&queue_close>();
                v[9] = entryAddr<&queue_get_error_event>();
                v[10] = entryAddr<&queue_retrieve_error_record>();
                v[11] = entryAddr<&queue_query>();
                v[12] = entryAddr<&queue_enqueue_set_event>(); // IDStorageQueueX1
                v[13] = entryAddr<&queue_query1>();            // IDStorageQueueX2
                return v;
            }();
            return t.data();
        }

        Hresult createQueue(const DstorageQueueDesc1& desc, const Guid* riid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (desc.capacity < kMinQueueCapacity || desc.capacity > kMaxQueueCapacity)
            {
                return kHrDsInvalidQueueCapacity;
            }
            if (desc.source_type != kSourceFile && desc.source_type != kSourceMemory)
            {
                return kHrDsInvalidSourceType;
            }
            if (desc.priority < kPriorityLow || desc.priority > kPriorityRealtime)
            {
                return kHrDsInvalidQueuePriority;
            }
            if (desc.source_type == kSourceMemory && desc.priority != kPriorityRealtime)
            {
                return kHrDsInvalidMemoryQueuePriority;
            }
            if (desc.options & ~kQueueOptAutoSubmitDisabled)
            {
                return kHrDsReservedFields;
            }
            if (!riidOk(kQueueIids, riid))
            {
                return kHrNoInterface;
            }
            auto* q = new DsQueue();
            q->destroy = &destroyAs<DsQueue>;
            q->vtable = queueVtable();
            q->area = "DStorage queue";
            setIids(*q, kQueueIids);
            q->name = desc.name ? desc.name : "";
            q->desc = desc;
            q->desc.name = q->name.c_str();
            counters().live_objects.fetch_add(1);
            auto& prio = priorityStats(desc.priority);
            raiseMax(prio.max_queues, prio.current_queues.fetch_add(1) + 1);
            prio.cumulative_queues.fetch_add(1);
            *out = q;
            return kHrOk;
        }

        Hresult AME_WINABI factory_create_queue(HleObject*, const DstorageQueueDesc* desc, const Guid* riid,
                                                void** out)
        {
            if (!desc)
            {
                if (out)
                {
                    *out = nullptr;
                }
                return kHrInvalidArg;
            }
            return createQueue(DstorageQueueDesc1{.source_type = desc->source_type,
                                                     .capacity = desc->capacity,
                                                     .priority = desc->priority,
                                                     .name = desc->name,
                                                     .options = 0},
                                riid, out);
        }

        Hresult AME_WINABI factory_create_queue1(HleObject*, const DstorageQueueDesc1* desc, const Guid* riid,
                                                 void** out)
        {
            if (!desc)
            {
                if (out)
                {
                    *out = nullptr;
                }
                return kHrInvalidArg;
            }
            return createQueue(*desc, riid, out);
        }

        std::optional<std::filesystem::path> resolveHostPath(const std::string& guest)
        {
            const auto& env = environment();
            if (!env.filesystem)
            {
                return std::filesystem::path(guest);
            }
            std::string win = guest;
            const bool absolute = win.size() >= 2 && win[1] == ':';
            const bool nt_prefixed = win.starts_with("\\\\") || win.starts_with("\\??\\");
            if (!absolute && !nt_prefixed)
            {
                std::string root = env.package_root;
                if (!root.empty() && root.back() != '\\')
                {
                    root.push_back('\\');
                }
                win = root + win;
            }
            auto resolved = env.filesystem->resolve(win);
            if (!resolved || !resolved->exists || resolved->is_directory)
            {
                return std::nullopt;
            }
            return resolved->host_path;
        }

        Hresult AME_WINABI factory_open_file(HleObject*, const char16_t* path, const Guid* riid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!path)
            {
                return kHrInvalidArg;
            }
            if (!riidOk(kFileIids, riid))
            {
                return kHrNoInterface;
            }
            std::u16string wide(path);
            const std::string utf8 = nt::Vfs::utf16ToUtf8(wide);
            const auto host = resolveHostPath(utf8);
            if (!host)
            {
                return kHrFileNotFound;
            }
            std::FILE* fp = std::fopen(host->string().c_str(), "rb");
            if (!fp)
            {
                return kHrFileNotFound;
            }
            auto* file = new DsFile();
            file->destroy = &destroyAs<DsFile>;
            file->vtable = fileVtable();
            file->area = "DStorage file";
            setIids(*file, kFileIids);
            file->fp = fp;
            file->path = std::move(wide);
            auto& c = counters();
            c.live_objects.fetch_add(1);
            raiseMax(c.max_open_files, c.open_files.fetch_add(1) + 1);
            c.cumulative_files.fetch_add(1);
            *out = file;
            return kHrOk;
        }

        Hresult AME_WINABI factory_create_status_array(HleObject*, uint32_t capacity, const char* /*name*/,
                                                       const Guid* riid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (capacity == 0)
            {
                return kHrInvalidArg;
            }
            if (!riidOk(kStatusArrayIids, riid))
            {
                return kHrNoInterface;
            }
            auto* arr = new DsStatusArray();
            arr->destroy = &destroyAs<DsStatusArray>;
            arr->vtable = statusVtable();
            arr->area = "DStorage status array";
            setIids(*arr, kStatusArrayIids);
            arr->capacity = capacity;
            arr->entries = std::make_unique<DsStatusArray::Entry[]>(capacity);
            *out = arr;
            return kHrOk;
        }

        Hresult AME_WINABI factory_set_cpu_affinity(HleObject*, uint64_t)
        {
            return kHrOk;
        }

        void AME_WINABI factory_set_debug_flags(HleObject*, uint32_t) {}

        Hresult AME_WINABI factorySetStagingBufferSize(HleObject*, uint32_t size)
        {
            // DSTORAGE_STAGING_BUFFER_SIZE: 0, or 16..32 MiB in 4 MiB steps.
            constexpr uint32_t kMiB = 1048576;
            const bool valid = size == 0 || (size >= 16 * kMiB && size <= 32 * kMiB && size % (4 * kMiB) == 0);
            if (!valid)
            {
                return kHrDsInvalidStagingBufferSize;
            }
            if (counters().live_objects.load() != 0)
            {
                return kHrDsStagingBufferLocked;
            }
            return kHrOk;
        }

        void AME_WINABI factory_get_stats(HleObject*, DstorageStats* out)
        {
            auto& c = counters();
            DstorageStats s{};
            for (size_t i = 0; i < std::size(s.priority); ++i)
            {
                const auto& p = c.priority[i];
                s.priority[i] = DstoragePriorityStats{
                    .current_queue_count = p.current_queues.load(),
                    .max_queue_count = p.max_queues.load(),
                    .cumulative_queue_count = p.cumulative_queues.load(),
                    .total_status_count = p.statuses.load(),
                    .total_fence_count = p.fences.load(),
                    .pending_request_count = 0, // requests run to completion inside Submit
                    .total_request_count = p.requests.load(),
                    .total_request_source_byte_count = p.source_bytes.load(),
                    .total_request_destination_byte_count = p.destination_bytes.load(),
                };
            }
            s.total_storage_request_count = c.storage_requests.load();
            s.total_decompression_request_count = c.decompressions.load();
            s.decompression_errors = c.decompression_errors.load();
            s.current_open_file_count = c.open_files.load();
            s.max_open_file_count = c.max_open_files.load();
            s.cumulative_open_file_count = c.cumulative_files.load();
            s.error_count = c.errors.load();
            (void)copyStructOut(out, sizeof(*out), s);
        }

        Hresult AME_WINABI factory_query_interface(HleObject* self, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!iid)
            {
                return kHrInvalidArg;
            }
            if (!iidIn(kFactoryIids, *iid))
            {
                return kHrNoInterface;
            }
            *out = self;
            return kHrOk;
        }

        HleObject* factory()
        {
            static const auto table = [] {
                auto t = makeVtable<11>();
                t[0] = entryAddr<&factory_query_interface>();
                t[3] = entryAddr<&factory_create_queue>();
                t[4] = entryAddr<&factory_open_file>();
                t[5] = entryAddr<&factory_create_status_array>();
                t[6] = entryAddr<&factory_set_cpu_affinity>();
                t[7] = entryAddr<&factory_set_debug_flags>();
                t[8] = entryAddr<&factorySetStagingBufferSize>();
                t[9] = entryAddr<&factory_get_stats>();      // IDStorageFactoryX1
                t[10] = entryAddr<&factory_create_queue1>(); // IDStorageFactoryX2
                return t;
            }();
            static HleObject obj{table.data(), "DStorage factory"};
            return &obj;
        }

        Hresult AME_WINABI hle_dstorage_get_factory(const Guid* riid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!riid || !iidIn(kFactoryIids, *riid))
            {
                AME_LOG_WARN("XCRDAPI", "DStorageGetFactory: unknown interface %s",
                             riid ? formatGuid(*riid).c_str() : "(null)");
                return kHrNoInterface;
            }
            *out = factory();
            return kHrOk;
        }
    } // namespace

    namespace dstorage
    {
        namespace
        {
            // The chunk of each stream in one output group, from the mode names in dstorage_xs.h. The GDK's
            // directstorage-shuffles diagrams show group k taking bytes [k * chunk, (k + 1) * chunk) of every
            // stream, with the streams stored one after another, each `chunk / group` of the data.
            struct SwizzlePattern
            {
                uint32_t chunk_kib[5];
                uint32_t count;
            };
            constexpr SwizzlePattern kSwizzlePatterns[] = {
                {{}, 0},
                {{4, 4, 8}, 3},        // DSTORAGE_SWIZZLE_MODE_4K_4K_8K (BC1: e0, e1, indices)
                {{4, 4, 24}, 3},       // DSTORAGE_SWIZZLE_MODE_4K_4K_24K (BC4: r0, r1, indices)
                {{4, 12, 4, 4, 8}, 5}, // DSTORAGE_SWIZZLE_MODE_4K_12K_4K_4K_8K (BC3: a0/a1, a indices, e0, e1, indices)
                {{4, 12, 4, 12}, 4},   // DSTORAGE_SWIZZLE_MODE_4K_12K_4K_12K (BC5: r0/r1, r indices, g0/g1, g indices)
            };

            using BcpackDecompressFn = Hresult(AME_WINABI*)(size_t bc_index, void* output, size_t output_size,
                                                              const void* packed, size_t packed_size);
            using LoadLibraryExWFn = uint64_t(AME_WINABI*)(const char16_t* name, uint64_t file, uint32_t flags);

            // BCPackDecompress from the guest's BCPack.dll, loaded through kernelbase on first use.
            BcpackDecompressFn bcpackEntry()
            {
                static const BcpackDecompressFn fn = []() -> BcpackDecompressFn {
                    const auto& env = environment();
                    if (!env.resolve_guest_export)
                    {
                        return nullptr;
                    }
                    uint64_t addr = env.resolve_guest_export("BCPack.dll", "BCPackDecompress");
                    if (!addr)
                    {
                        const uint64_t load = env.resolve_guest_export("kernelbase.dll", "LoadLibraryExW");
                        static constexpr char16_t kName[] = u"BCPack.dll";
                        if (load && callGuest(reinterpret_cast<LoadLibraryExWFn>(load), kName, uint64_t{0}, 0u))
                        {
                            addr = env.resolve_guest_export("BCPack.dll", "BCPackDecompress");
                        }
                    }
                    if (!addr)
                    {
                        AME_LOG_WARN("XCRDAPI", "BCPack.dll is not loadable: BCPack requests fail with E_NOTIMPL");
                    }
                    return reinterpret_cast<BcpackDecompressFn>(addr);
                }();
                return fn;
            }
        } // namespace

        size_t swizzleGroupBytes(uint32_t mode) noexcept
        {
            if (mode >= std::size(kSwizzlePatterns))
            {
                return 0;
            }
            const auto& p = kSwizzlePatterns[mode];
            size_t kib = 0;
            for (uint32_t i = 0; i < p.count; ++i)
            {
                kib += p.chunk_kib[i];
            }
            return kib * 1024;
        }

        bool swizzle(uint32_t mode, std::span<const uint8_t> in, std::span<uint8_t> out) noexcept
        {
            const size_t group = swizzleGroupBytes(mode);
            if (group == 0 || in.size() != out.size() || in.size() % group != 0)
            {
                return false;
            }
            const auto& p = kSwizzlePatterns[mode];
            const size_t groups = in.size() / group;
            size_t stream_base = 0;
            size_t group_offset = 0;
            for (uint32_t i = 0; i < p.count; ++i)
            {
                const size_t chunk = size_t{p.chunk_kib[i]} * 1024;
                for (size_t g = 0; g < groups; ++g)
                {
                    std::memcpy(out.data() + g * group + group_offset, in.data() + stream_base + g * chunk, chunk);
                }
                stream_base += chunk * groups;
                group_offset += chunk;
            }
            return true;
        }

        Hresult bcpackDecompressDll(uint32_t bc_index, std::span<const uint8_t> packed, std::span<uint8_t> out)
        {
            const BcpackDecompressFn fn = bcpackEntry();
            if (!fn)
            {
                return kHrNotImpl;
            }
            return callGuest(fn, size_t{bc_index}, static_cast<void*>(out.data()), out.size(),
                              static_cast<const void*>(packed.data()), packed.size());
        }

        Hresult bcpackDecompress(uint32_t bc_index, std::span<const uint8_t> packed, std::span<uint8_t> out)
        {
            enum class Choice : uint8_t
            {
                both,
                native,
                dll,
            };
            static const Choice which = [] {
                const char* v = std::getenv("AME_BCPACK_DECODER");
                if (v && std::strcmp(v, "native") == 0)
                {
                    return Choice::native;
                }
                return v && std::strcmp(v, "dll") == 0 ? Choice::dll : Choice::both;
            }();
            static std::atomic<uint32_t> native_served{0};
            static std::atomic<uint32_t> dll_served{0};
            if (which != Choice::dll)
            {
                bcpack::DecodeInfo info{};
                const bcpack::Status st = bcpack::decode(bc_index, packed, out, &info);
                const bool keep = st == bcpack::Status::ok ||
                                  (which == Choice::native && st == bcpack::Status::incomplete_tables);
                if (keep)
                {
                    native_served.fetch_add(1, std::memory_order_relaxed);
                    return kHrOk;
                }
                if (which == Choice::native)
                {
                    return st == bcpack::Status::unsupported ? kHrNotImpl : kHrFail;
                }
                if (st != bcpack::Status::unsupported)
                {
                    AME_LOG_DEBUG("XCRDAPI", "BCPack mode %u stream (%zu -> %zu bytes): native decoder %s (%zu blocks "
                                             "uncertain), using BCPack.dll",
                                  bc_index, packed.size(), out.size(),
                                  st == bcpack::Status::invalid_stream ? "rejected it" : "lacks table entries",
                                  info.uncertain_blocks);
                }
            }
            const Hresult hr = bcpackDecompressDll(bc_index, packed, out);
            if (!hrFailed(hr) && dll_served.fetch_add(1, std::memory_order_relaxed) % 256 == 0)
            {
                AME_LOG_INFO("XCRDAPI", "BCPack streams decoded: %u native, %u through BCPack.dll",
                             native_served.load(), dll_served.load());
            }
            return hr;
        }
    } // namespace dstorage

    void registerDstorageExports(HleRegistry& reg)
    {
        reg.registerExport("XCRDAPI.dll", "DStorageGetFactory", entryAddr<&hle_dstorage_get_factory>());
    }
} // namespace ame::xbox
