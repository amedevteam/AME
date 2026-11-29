// MMDevice API / SpatialAudioClient COM lifecycle, ITU-R BS.775 stereo downmix, volume/EOS, clipping/NaN
// sanitization, overrun protection, and clock thread restart tests.

#include "nt/nt_structs.hpp"
#include "platform/host_audio.hpp"
#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/hle_registry.hpp"
#include "xbox/wave_format.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
    using namespace ame::xbox;

    int g_failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                                     \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    constexpr Guid kIidUnknown{0x00000000, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
    constexpr Guid kClsidMmDeviceEnumerator{0xbcde0395, 0xe52f, 0x467c, {0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e}};
    constexpr Guid kIidMmDeviceEnumerator{0xa95664d2, 0x9614, 0x4f35, {0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6}};
    constexpr Guid kIidMmDeviceCollection{0x0bd7a1be, 0x7a1a, 0x44db, {0x83, 0x97, 0xcc, 0x53, 0x92, 0x38, 0x7b, 0x5e}};
    constexpr Guid kIidMmDevice{0xd666063f, 0x1587, 0x4e43, {0x81, 0xf1, 0xb9, 0x48, 0xe8, 0x07, 0x36, 0x3f}};
    constexpr Guid kIidPropertyStore{0x886d8eeb, 0x8cf2, 0x4446, {0x8d, 0x02, 0xcd, 0xba, 0x1d, 0xbd, 0xcf, 0x99}};
    constexpr Guid kIidAudioClient{0x1cb9ad4c, 0xdbfa, 0x4c32, {0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2}};
    constexpr Guid kIidSpatialAudioClient{0xbbf8e066, 0xaaaa, 0x49be, {0x9a, 0x4d, 0xfd, 0x2a, 0x85, 0x8e, 0xa2, 0x7f}};
    constexpr Guid kIidSpatialAudioObjectRenderStream{
        0xbab5f473, 0xb423, 0x477b, {0x85, 0xf5, 0xb5, 0xa3, 0x32, 0xa0, 0x41, 0x53}};
    constexpr Guid kSubtypeIeeeFloat{0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};

    struct PropertyKey
    {
        Guid fmtid{};
        uint32_t pid{};
    };
    constexpr PropertyKey kPkeyFormFactor{{0x1da5d803, 0xd492, 0x4edd, {0x8c, 0x23, 0xe0, 0xc0, 0xff, 0xee, 0x7f, 0x0e}}, 0};
    constexpr PropertyKey kPkeyFriendlyName{{0xa45c254e, 0xdf1c, 0x4efd, {0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0}}, 14};

#pragma pack(push, 1)
    struct Waveformatextensible
    {
        Waveformatex format{};
        uint16_t valid_bits_per_sample{};
        uint32_t channel_mask{};
        Guid sub_format{};
    };
#pragma pack(pop)

    struct SpatialStreamParams
    {
        uint64_t object_format{};
        uint32_t static_object_type_mask{};
        uint32_t min_dynamic_object_count{};
        uint32_t max_dynamic_object_count{};
        uint32_t category{};
        uint64_t event_handle{};
        uint64_t notify_object{};
    };

    template <typename Fn>
    Fn slot(void* obj, size_t index)
    {
        const auto* vtable = *static_cast<const uint64_t* const*>(obj);
        return reinterpret_cast<Fn>(vtable[index]);
    }

    using QiFn = Hresult(AME_WINABI*)(void*, const Guid*, void**);
    using RefFn = uint32_t(AME_WINABI*)(void*);

    uint32_t comRelease(void* obj)
    {
        return slot<RefFn>(obj, 2)(obj);
    }

    class MockHostAudio final : public ame::platform::HostAudioOutput
    {
      public:
        explicit MockHostAudio(uint32_t channels = 2) : desc_{48000, channels}
        {
        }

        const ame::platform::HostAudioDesc& format() const noexcept override
        {
            return desc_;
        }

        void write(const float* samples, size_t frames) override
        {
            std::lock_guard lock(mutex_);
            const size_t n = frames * desc_.channels;
            captured_.insert(captured_.end(), samples, samples + n);
            ++write_calls_;
        }

        size_t queuedFrames() const override
        {
            return queued_.load(std::memory_order_acquire);
        }

        void setQueuedFrames(size_t q)
        {
            queued_.store(q, std::memory_order_release);
        }

        std::vector<float> takeCaptured()
        {
            std::lock_guard lock(mutex_);
            std::vector<float> out;
            out.swap(captured_);
            return out;
        }

        uint32_t writeCalls() const
        {
            std::lock_guard lock(mutex_);
            return write_calls_;
        }

      private:
        ame::platform::HostAudioDesc desc_;
        mutable std::mutex mutex_{};
        std::vector<float> captured_{};
        uint32_t write_calls_{0};
        std::atomic<size_t> queued_{0};
    };

    std::atomic<uint32_t> g_event_ticks{0};
    std::atomic<uint64_t> g_last_event_handle{0};

    int32_t AME_WINABI mockSetEvent(uint64_t handle)
    {
        g_last_event_handle.store(handle, std::memory_order_relaxed);
        g_event_ticks.fetch_add(1, std::memory_order_release);
        return 1;
    }

    bool near(float a, float b, float eps = 1e-5f)
    {
        return std::abs(a - b) <= eps;
    }

    void testEnumeratorDeviceAndAudioClient()
    {
        void* obj = nullptr;
        const Guid unknown_clsid{1, 2, 3, {4, 5, 6, 7, 8, 9, 10, 11}};
        CHECK(mmdevapiCreateInstance(unknown_clsid, kIidMmDeviceEnumerator, &obj) == kHrClassNotRegistered);
        CHECK(mmdevapiCreateInstance(kClsidMmDeviceEnumerator, kIidAudioClient, &obj) == kHrNoInterface);
        CHECK(mmdevapiCreateInstance(kClsidMmDeviceEnumerator, kIidMmDeviceEnumerator, &obj) == kHrOk && obj != nullptr);

        // QueryInterface + AddRef / Release refcount checks.
        void* unk = nullptr;
        CHECK(slot<QiFn>(obj, 0)(obj, &kIidUnknown, &unk) == kHrOk && unk == obj);
        CHECK(comRelease(unk) == 1);

        // EnumAudioEndpoints: render & all return 1 active device, capture returns 0, bad args fail.
        using EnumFn = Hresult(AME_WINABI*)(void*, uint32_t, uint32_t, void**);
        using CountFn = Hresult(AME_WINABI*)(void*, uint32_t*);
        using ItemFn = Hresult(AME_WINABI*)(void*, uint32_t, void**);
        void* col = nullptr;
        CHECK(slot<EnumFn>(obj, 3)(obj, 99, 1, &col) == kHrInvalidArg);
        CHECK(slot<EnumFn>(obj, 3)(obj, 0, 0, &col) == kHrInvalidArg);
        CHECK(slot<EnumFn>(obj, 3)(obj, 1 /*capture*/, 1, &col) == kHrOk && col != nullptr);
        uint32_t count = 99;
        CHECK(slot<CountFn>(col, 3)(col, &count) == kHrOk && count == 0);
        void* dev = nullptr;
        CHECK(slot<ItemFn>(col, 4)(col, 0, &dev) == kHrInvalidArg);
        CHECK(comRelease(col) == 0);

        CHECK(slot<EnumFn>(obj, 3)(obj, 0 /*render*/, 1 /*active*/, &col) == kHrOk && col != nullptr);
        CHECK(slot<QiFn>(col, 0)(col, &kIidMmDeviceCollection, &unk) == kHrOk && unk == col);
        CHECK(comRelease(unk) == 1);
        CHECK(slot<CountFn>(col, 3)(col, &count) == kHrOk && count == 1);
        CHECK(slot<ItemFn>(col, 4)(col, 0, &dev) == kHrOk && dev != nullptr);
        CHECK(slot<QiFn>(dev, 0)(dev, &kIidMmDevice, &unk) == kHrOk && unk == dev);
        CHECK(comRelease(unk) == 1);
        CHECK(comRelease(col) == 0);

        // GetDefaultAudioEndpoint & GetDevice (including short string to guard against OOB compare).
        using GetDefaultFn = Hresult(AME_WINABI*)(void*, uint32_t, uint32_t, void**);
        using GetDeviceFn = Hresult(AME_WINABI*)(void*, const char16_t*, void**);
        void* dev2 = nullptr;
        CHECK(slot<GetDefaultFn>(obj, 4)(obj, 1 /*capture*/, 0, &dev2) == static_cast<Hresult>(0x80070490));
        CHECK(slot<GetDefaultFn>(obj, 4)(obj, 0 /*render*/, 0, &dev2) == kHrOk && dev2 != nullptr);

        using GetIdFn = Hresult(AME_WINABI*)(void*, char16_t**);
        using GetStateFn = Hresult(AME_WINABI*)(void*, uint32_t*);
        char16_t* id = nullptr;
        uint32_t state = 0;
        CHECK(slot<GetIdFn>(dev, 5)(dev, &id) == kHrOk && id != nullptr);
        CHECK(slot<GetStateFn>(dev, 6)(dev, &state) == kHrOk && state == 1);

        void* dev3 = nullptr;
        CHECK(slot<GetDeviceFn>(obj, 5)(obj, u"x", &dev3) == static_cast<Hresult>(0x80070490) && dev3 == nullptr);
        CHECK(slot<GetDeviceFn>(obj, 5)(obj, id, &dev3) == kHrOk && dev3 != nullptr);
        std::free(id);
        CHECK(comRelease(dev3) == 0);
        CHECK(comRelease(dev2) == 0);

        // Register/Unregister notification callbacks.
        using RegNotifyFn = Hresult(AME_WINABI*)(void*, void*);
        CHECK(slot<RegNotifyFn>(obj, 6)(obj, nullptr) == kHrPointer);
        int dummy_client = 0;
        CHECK(slot<RegNotifyFn>(obj, 6)(obj, &dummy_client) == kHrOk);
        CHECK(slot<RegNotifyFn>(obj, 7)(obj, &dummy_client) == kHrOk);

        // IPropertyStore.
        using OpenPropsFn = Hresult(AME_WINABI*)(void*, uint32_t, void**);
        using GetAtFn = Hresult(AME_WINABI*)(void*, uint32_t, PropertyKey*);
        using GetValFn = Hresult(AME_WINABI*)(void*, const PropertyKey*, ame::nt::Propvariant64*);
        void* props = nullptr;
        CHECK(slot<OpenPropsFn>(dev, 4)(dev, 0, &props) == kHrOk && props != nullptr);
        CHECK(slot<QiFn>(props, 0)(props, &kIidPropertyStore, &unk) == kHrOk && unk == props);
        CHECK(comRelease(unk) == 1);
        CHECK(slot<CountFn>(props, 3)(props, &count) == kHrOk && count == 2);
        PropertyKey k{};
        CHECK(slot<GetAtFn>(props, 4)(props, 0, &k) == kHrOk);
        CHECK(slot<GetAtFn>(props, 4)(props, 2, &k) == kHrInvalidArg);
        ame::nt::Propvariant64 pv{};
        CHECK(slot<GetValFn>(props, 5)(props, &kPkeyFormFactor, &pv) == kHrOk);
        CHECK(pv.vt == ame::nt::kVtUi4 && pv.ulong_value == 9);
        CHECK(slot<GetValFn>(props, 5)(props, &kPkeyFriendlyName, &pv) == kHrOk);
        CHECK(pv.vt == ame::nt::kVtLpwstr && pv.pointer != 0);
        CHECK(std::u16string_view(reinterpret_cast<const char16_t*>(pv.pointer)) == u"Speakers (HDMI)");
        std::free(reinterpret_cast<void*>(pv.pointer));
        const PropertyKey unknown_key{unknown_clsid, 99};
        CHECK(slot<GetValFn>(props, 5)(props, &unknown_key, &pv) == kHrOk && pv.vt == 0);
        CHECK(comRelease(props) == 0);

        // IMMDevice::Activate -> IAudioClient.
        using ActivateFn = Hresult(AME_WINABI*)(void*, const Guid*, uint32_t, const ame::nt::Propvariant64*, void**);
        void* audio_client = nullptr;
        CHECK(slot<ActivateFn>(dev, 3)(dev, &kIidAudioClient, 0, nullptr, &audio_client) == kHrOk &&
              audio_client != nullptr);
        using GetMixFmtFn = Hresult(AME_WINABI*)(void*, Waveformatex**);
        using GetPeriodFn = Hresult(AME_WINABI*)(void*, int64_t*, int64_t*);
        Waveformatex* mix_fmt = nullptr;
        CHECK(slot<GetMixFmtFn>(audio_client, 8)(audio_client, &mix_fmt) == kHrOk && mix_fmt != nullptr);
        if (mix_fmt)
        {
            const auto* ext = reinterpret_cast<const Waveformatextensible*>(mix_fmt);
            CHECK(mix_fmt->format_tag == kWaveFormatExtensible && mix_fmt->channels == 2 &&
                  mix_fmt->samples_per_sec == 48000 && mix_fmt->bits_per_sample == 32 &&
                  ext->sub_format == kSubtypeIeeeFloat);
            std::free(mix_fmt);
        }
        int64_t def_period = 0;
        int64_t min_period = 0;
        CHECK(slot<GetPeriodFn>(audio_client, 9)(audio_client, &def_period, &min_period) == kHrOk);
        CHECK(def_period == 100000 && min_period == 100000);
        CHECK(comRelease(audio_client) == 0);

        CHECK(comRelease(dev) == 0);
        CHECK(comRelease(obj) == 0);
    }

    void testSpatialClientMixingAndClock()
    {
        MockHostAudio host_audio(2);
        std::vector<std::thread> guest_threads;
        HleEnvironment env{};
        env.audio = &host_audio;
        env.resolve_guest_export = [](std::string_view dll, std::string_view name) -> uint64_t {
            if (dll == "kernelbase.dll" && name == "SetEvent")
            {
                return reinterpret_cast<uint64_t>(&mockSetEvent);
            }
            return 0;
        };
        env.start_guest_thread = [&](GuestThreadRoutine routine, void* arg) -> bool {
            guest_threads.emplace_back([routine, arg] { routine(arg); });
            return true;
        };
        hleConfigure(std::move(env));

        void* enumerator = nullptr;
        void* dev = nullptr;
        void* spatial = nullptr;
        CHECK(mmdevapiCreateInstance(kClsidMmDeviceEnumerator, kIidMmDeviceEnumerator, &enumerator) == kHrOk);
        using GetDefaultFn = Hresult(AME_WINABI*)(void*, uint32_t, uint32_t, void**);
        using ActivateFn = Hresult(AME_WINABI*)(void*, const Guid*, uint32_t, const ame::nt::Propvariant64*, void**);
        CHECK(slot<GetDefaultFn>(enumerator, 4)(enumerator, 0, 0, &dev) == kHrOk);
        CHECK(slot<ActivateFn>(dev, 3)(dev, &kIidSpatialAudioClient, 0, nullptr, &spatial) == kHrOk &&
              spatial != nullptr);

        // Capability queries.
        using GetPosFn = Hresult(AME_WINABI*)(void*, uint32_t, float*, float*, float*);
        using GetU32Fn = Hresult(AME_WINABI*)(void*, uint32_t*);
        using GetFmtEnumFn = Hresult(AME_WINABI*)(void*, void**);
        using GetMaxFramesFn = Hresult(AME_WINABI*)(void*, const Waveformatex*, uint32_t*);
        using IsFmtFn = Hresult(AME_WINABI*)(void*, const Waveformatex*);
        using IsStreamFn = Hresult(AME_WINABI*)(void*, const Guid*, const ame::nt::Propvariant64*);
        using ActivateStreamFn = Hresult(AME_WINABI*)(void*, const ame::nt::Propvariant64*, const Guid*, void**);

        float x = 0, y = 0, z = 0;
        CHECK(slot<GetPosFn>(spatial, 3)(spatial, 0x2 /*FrontLeft*/, &x, &y, &z) == kHrOk);
        CHECK(near(x, -0.5f) && near(y, 0.0f) && near(z, -0.8660254f, 1e-4f));
        CHECK(slot<GetPosFn>(spatial, 3)(spatial, 0x1 /*Dynamic*/, &x, &y, &z) == kHrInvalidArg);

        uint32_t mask = 0;
        uint32_t max_dyn = 99;
        CHECK(slot<GetU32Fn>(spatial, 4)(spatial, &mask) == kHrOk && mask == 0x1FFE);
        CHECK(slot<GetU32Fn>(spatial, 5)(spatial, &max_dyn) == kHrOk && max_dyn == 0);

        void* fmt_enum = nullptr;
        CHECK(slot<GetFmtEnumFn>(spatial, 6)(spatial, &fmt_enum) == kHrOk && fmt_enum != nullptr);
        uint32_t fmt_count = 0;
        const Waveformatex* obj_fmt = nullptr;
        using GetFmtFn = Hresult(AME_WINABI*)(void*, uint32_t, const Waveformatex**);
        CHECK(slot<GetU32Fn>(fmt_enum, 3)(fmt_enum, &fmt_count) == kHrOk && fmt_count == 1);
        CHECK(slot<GetFmtFn>(fmt_enum, 4)(fmt_enum, 0, &obj_fmt) == kHrOk && obj_fmt != nullptr);
        CHECK(slot<GetFmtFn>(fmt_enum, 4)(fmt_enum, 1, &obj_fmt) == kHrInvalidArg);
        CHECK(slot<GetFmtFn>(fmt_enum, 4)(fmt_enum, 0, &obj_fmt) == kHrOk && obj_fmt != nullptr);
        CHECK(comRelease(fmt_enum) == 0);

        uint32_t max_frames = 0;
        CHECK(slot<GetMaxFramesFn>(spatial, 7)(spatial, obj_fmt, &max_frames) == kHrOk && max_frames == 480);
        CHECK(slot<IsFmtFn>(spatial, 8)(spatial, obj_fmt) == kHrOk);
        Waveformatex bad_fmt = *obj_fmt;
        bad_fmt.channels = 2;
        CHECK(slot<IsFmtFn>(spatial, 8)(spatial, &bad_fmt) == static_cast<Hresult>(0x88890008));
        CHECK(slot<IsStreamFn>(spatial, 9)(spatial, &kIidSpatialAudioObjectRenderStream, nullptr) == kHrOk);
        CHECK(slot<IsStreamFn>(spatial, 9)(spatial, &kIidAudioClient, nullptr) == kHrNoInterface);

        // ActivateSpatialAudioStream: rejects dynamic min > 0, accepts static 7.1.4 bed.
        SpatialStreamParams params{};
        params.object_format = reinterpret_cast<uint64_t>(obj_fmt);
        params.static_object_type_mask = 0x1FFE;
        params.min_dynamic_object_count = 1;
        params.max_dynamic_object_count = 1;
        params.event_handle = 0xCAFE;
        ame::nt::Propvariant64 pv{};
        pv.vt = ame::nt::kVtBlob;
        pv.blob.size = sizeof(params);
        pv.blob.data = reinterpret_cast<uint64_t>(&params);

        void* stream = nullptr;
        CHECK(slot<ActivateStreamFn>(spatial, 10)(spatial, &pv, &kIidSpatialAudioObjectRenderStream, &stream) ==
              static_cast<Hresult>(0x88890103));
        params.min_dynamic_object_count = 0;
        params.max_dynamic_object_count = 0;
        g_event_ticks.store(0);
        CHECK(slot<ActivateStreamFn>(spatial, 10)(spatial, &pv, &kIidSpatialAudioObjectRenderStream, &stream) == kHrOk &&
              stream != nullptr);

        // Clock thread must signal the stream's event every 10 ms.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
        while (g_event_ticks.load(std::memory_order_acquire) < 3 && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(g_event_ticks.load() >= 3);
        CHECK(g_last_event_handle.load() == 0xCAFE);

        // Stop pauses event ticks.
        using VoidHrFn = Hresult(AME_WINABI*)(void*);
        CHECK(slot<VoidHrFn>(stream, 6 /*Stop*/)(stream) == kHrOk);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const uint32_t ticks_after_stop = g_event_ticks.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(35));
        CHECK(g_event_ticks.load() == ticks_after_stop);

        // Activate static objects: FrontLeft (0x2), FrontRight (0x4), FrontCenter (0x8), LFE (0x10), SideLeft (0x20).
        using ActivateObjFn = Hresult(AME_WINABI*)(void*, uint32_t, void**);
        using BeginFn = Hresult(AME_WINABI*)(void*, uint32_t*, uint32_t*);
        using GetBufFn = Hresult(AME_WINABI*)(void*, uint8_t**, uint32_t*);
        using SetEosFn = Hresult(AME_WINABI*)(void*, uint32_t);
        using SetVolFn = Hresult(AME_WINABI*)(void*, float);

        void* fl = nullptr;
        void* fr = nullptr;
        void* fc = nullptr;
        void* lfe = nullptr;
        void* sl = nullptr;
        void* dup = nullptr;
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x1 /*dynamic*/, &dup) == static_cast<Hresult>(0x88890103));
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x20000 /*not in mask*/, &dup) == static_cast<Hresult>(0x8889010B));
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x2, &fl) == kHrOk && fl != nullptr);
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x2, &dup) == static_cast<Hresult>(0x8889010C));
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x4, &fr) == kHrOk && fr != nullptr);
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x8, &fc) == kHrOk && fc != nullptr);
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x10, &lfe) == kHrOk && lfe != nullptr);
        CHECK(slot<ActivateObjFn>(stream, 10)(stream, 0x20, &sl) == kHrOk && sl != nullptr);

        // Out-of-order checks before BeginUpdatingAudioObjects.
        uint8_t* buf = nullptr;
        uint32_t bytes = 0;
        CHECK(slot<GetBufFn>(fl, 3)(fl, &buf, &bytes) == static_cast<Hresult>(0x88890101));
        CHECK(slot<VoidHrFn>(stream, 9 /*EndUpdating*/)(stream) == static_cast<Hresult>(0x88890101));

        // Pass 1: Pure stereo separation + LFE exclusion.
        uint32_t dyn = 99;
        uint32_t frames = 0;
        CHECK(slot<BeginFn>(stream, 8)(stream, &dyn, &frames) == kHrOk && dyn == 0 && frames == 480);
        CHECK(slot<BeginFn>(stream, 8)(stream, &dyn, &frames) == static_cast<Hresult>(0x88890101));
        CHECK(slot<GetBufFn>(fl, 3)(fl, &buf, &bytes) == kHrOk && bytes == 480 * 4);
        std::fill_n(reinterpret_cast<float*>(buf), 480, 0.4f);
        CHECK(slot<GetBufFn>(fr, 3)(fr, &buf, &bytes) == kHrOk);
        std::fill_n(reinterpret_cast<float*>(buf), 480, -0.25f);
        CHECK(slot<GetBufFn>(lfe, 3)(lfe, &buf, &bytes) == kHrOk);
        std::fill_n(reinterpret_cast<float*>(buf), 480, 0.9f); // LFE must not bleed into stereo mix
        CHECK(slot<VoidHrFn>(stream, 9)(stream) == kHrOk);

        auto cap = host_audio.takeCaptured();
        CHECK(cap.size() == 480 * 2);
        if (cap.size() == 480 * 2)
        {
            CHECK(near(cap[0], 0.4f) && near(cap[1], -0.25f));
            CHECK(near(cap[958], 0.4f) && near(cap[959], -0.25f));
        }

        // Pass 2: FrontCenter (-3 dB both) + SideLeft (-3 dB left, 0 right) + SetVolume + SetEndOfStream.
        CHECK(slot<SetVolFn>(fc, 8)(fc, -0.1f) == kHrInvalidArg);
        CHECK(slot<SetVolFn>(fc, 8)(fc, 1.5f) == kHrInvalidArg);
        CHECK(slot<SetVolFn>(fc, 8)(fc, std::numeric_limits<float>::quiet_NaN()) == kHrInvalidArg);
        CHECK(slot<SetVolFn>(fc, 8)(fc, 0.5f) == kHrOk);

        CHECK(slot<BeginFn>(stream, 8)(stream, &dyn, &frames) == kHrOk);
        CHECK(slot<GetBufFn>(fc, 3)(fc, &buf, &bytes) == kHrOk);
        std::fill_n(reinterpret_cast<float*>(buf), 480, 1.0f);
        CHECK(slot<SetEosFn>(fc, 4)(fc, 500) == kHrInvalidArg);
        CHECK(slot<SetEosFn>(fc, 4)(fc, 100) == kHrOk);
        CHECK(slot<GetBufFn>(sl, 3)(sl, &buf, &bytes) == kHrOk);
        std::fill_n(reinterpret_cast<float*>(buf), 480, 0.5f);
        CHECK(slot<VoidHrFn>(stream, 9)(stream) == kHrOk);

        cap = host_audio.takeCaptured();
        CHECK(cap.size() == 480 * 2);
        constexpr float kInvSqrt2 = 0.70710678f;
        if (cap.size() == 480 * 2)
        {
            // First 100 frames: fc (1.0 * 0.5 * invSqrt2 both) + sl (0.5 * invSqrt2 left only).
            CHECK(near(cap[0], kInvSqrt2 * 1.0f, 1e-4f));
            CHECK(near(cap[1], kInvSqrt2 * 0.5f, 1e-4f));
            // Frames 100..479: fc silent (EOS), only sl remains.
            CHECK(near(cap[200], kInvSqrt2 * 0.5f, 1e-4f));
            CHECK(near(cap[201], 0.0f, 1e-4f));
        }

        // Pass 3: Clipping clamp and NaN/Inf sanitization.
        CHECK(slot<BeginFn>(stream, 8)(stream, &dyn, &frames) == kHrOk);
        CHECK(slot<GetBufFn>(fl, 3)(fl, &buf, &bytes) == kHrOk);
        auto* fl_pcm = reinterpret_cast<float*>(buf);
        std::fill_n(fl_pcm, 480, 0.0f);
        fl_pcm[0] = 2.5f;
        fl_pcm[1] = -3.0f;
        fl_pcm[2] = std::numeric_limits<float>::quiet_NaN();
        fl_pcm[3] = std::numeric_limits<float>::infinity();
        CHECK(slot<VoidHrFn>(stream, 9)(stream) == kHrOk);

        cap = host_audio.takeCaptured();
        CHECK(cap.size() == 480 * 2);
        if (cap.size() == 480 * 2)
        {
            CHECK(cap[0] == 1.0f && cap[2] == -1.0f && cap[4] == 0.0f && cap[6] == 0.0f);
        }

        // Pass 4: Overrun protection drops pass when host audio has > 10 passes queued.
        host_audio.setQueuedFrames(11 * 480);
        const uint32_t calls_before = host_audio.writeCalls();
        CHECK(slot<BeginFn>(stream, 8)(stream, &dyn, &frames) == kHrOk);
        CHECK(slot<GetBufFn>(fl, 3)(fl, &buf, &bytes) == kHrOk);
        std::fill_n(reinterpret_cast<float*>(buf), 480, 0.2f);
        CHECK(slot<VoidHrFn>(stream, 9)(stream) == kHrOk);
        CHECK(host_audio.writeCalls() == calls_before);

        CHECK(comRelease(sl) == 0);
        CHECK(comRelease(lfe) == 0);
        CHECK(comRelease(fc) == 0);
        CHECK(comRelease(fr) == 0);
        CHECK(comRelease(fl) == 0);
        CHECK(comRelease(stream) == 0);

        // Shutdown & restart check: mmdevapiShutdown must cleanly stop the clock and allow a fresh session.
        mmdevapiShutdown();
        for (auto& t : guest_threads)
        {
            t.join();
        }
        guest_threads.clear();

        g_event_ticks.store(0);
        CHECK(slot<ActivateStreamFn>(spatial, 10)(spatial, &pv, &kIidSpatialAudioObjectRenderStream, &stream) == kHrOk &&
              stream != nullptr);
        const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
        while (g_event_ticks.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < deadline2)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(g_event_ticks.load() >= 2);

        CHECK(comRelease(stream) == 0);
        CHECK(comRelease(spatial) == 0);
        CHECK(comRelease(dev) == 0);
        CHECK(comRelease(enumerator) == 0);

        mmdevapiShutdown();
        for (auto& t : guest_threads)
        {
            t.join();
        }
        hleConfigure(HleEnvironment{});
    }
} // namespace

int main()
{
    testEnumeratorDeviceAndAudioClient();
    testSpatialClientMixingAndClock();
    if (g_failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_mmdevapi: ok\n");
    return 0;
}
