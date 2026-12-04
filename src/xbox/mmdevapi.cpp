// MMDevice API with one render endpoint, wired to the host audio output.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/wave_format.hpp"

#include "common/config.hpp"
#include "nt/guest_clock.hpp"
#include "nt/nt_structs.hpp"
#include "platform/host_audio.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace ame::xbox
{
    namespace
    {
        constexpr const char* kLog = "mmdevapi";

        constexpr Guid kIidUnknown{0x00000000, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
        constexpr Guid kClsidMmDeviceEnumerator{0xbcde0395, 0xe52f, 0x467c, {0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e}};
        constexpr Guid kIidMmDeviceEnumerator{0xa95664d2, 0x9614, 0x4f35, {0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6}};
        constexpr Guid kIidMmDeviceCollection{0x0bd7a1be, 0x7a1a, 0x44db, {0x83, 0x97, 0xcc, 0x53, 0x92, 0x38, 0x7b, 0x5e}};
        constexpr Guid kIidMmDevice{0xd666063f, 0x1587, 0x4e43, {0x81, 0xf1, 0xb9, 0x48, 0xe8, 0x07, 0x36, 0x3f}};
        constexpr Guid kIidPropertyStore{0x886d8eeb, 0x8cf2, 0x4446, {0x8d, 0x02, 0xcd, 0xba, 0x1d, 0xbd, 0xcf, 0x99}};
        constexpr Guid kIidAudioClient{0x1cb9ad4c, 0xdbfa, 0x4c32, {0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2}};
        constexpr Guid kIidSpatialAudioClient{0xbbf8e066, 0xaaaa, 0x49be, {0x9a, 0x4d, 0xfd, 0x2a, 0x85, 0x8e, 0xa2, 0x7f}};
        constexpr Guid kIidAudioFormatEnumerator{0xdcdaa858, 0x895a, 0x4a22, {0xa5, 0xeb, 0x67, 0xbd, 0xa5, 0x06, 0x09, 0x6d}};
        constexpr Guid kIidSpatialAudioObjectRenderStreamBase{
            0xfeaaf403, 0xc1d8, 0x450d, {0xaa, 0x05, 0xe0, 0xcc, 0xee, 0x75, 0x02, 0xa8}};
        constexpr Guid kIidSpatialAudioObjectRenderStream{
            0xbab5f473, 0xb423, 0x477b, {0x85, 0xf5, 0xb5, 0xa3, 0x32, 0xa0, 0x41, 0x53}};
        constexpr Guid kIidSpatialAudioObjectBase{0xcce0b8f2, 0x8d4d, 0x4efb, {0xa8, 0xcf, 0x3d, 0x6e, 0xcf, 0x1c, 0x30, 0xe0}};
        constexpr Guid kIidSpatialAudioObject{0xdde28967, 0x521b, 0x46e5, {0x8f, 0x00, 0xbd, 0x6f, 0x2b, 0xc8, 0xab, 0x1d}};
        constexpr Guid kSubtypeIeeeFloat{0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};

        // PROPERTYKEY (wtypes.h)
        struct PropertyKey
        {
            Guid fmtid{};
            uint32_t pid{};

            friend bool operator==(const PropertyKey& a, const PropertyKey& b) noexcept
            {
                return a.fmtid == b.fmtid && a.pid == b.pid;
            }
        };
        static_assert(sizeof(PropertyKey) == 20);

        constexpr PropertyKey kPkeyFormFactor{{0x1da5d803, 0xd492, 0x4edd, {0x8c, 0x23, 0xe0, 0xc0, 0xff, 0xee, 0x7f, 0x0e}}, 0};
        constexpr PropertyKey kPkeyFriendlyName{{0xa45c254e, 0xdf1c, 0x4efd, {0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0}}, 14};
        constexpr uint32_t kFormFactorDigitalAudioDisplayDevice = 9; // EndpointFormFactor
        constexpr std::array kPropertyKeys{kPkeyFormFactor, kPkeyFriendlyName};

        // WAVEFORMATEXTENSIBLE (mmreg.h, pack(1))
#pragma pack(push, 1)
        struct Waveformatextensible
        {
            Waveformatex format{};
            uint16_t valid_bits_per_sample{};
            uint32_t channel_mask{};
            Guid sub_format{};
        };
#pragma pack(pop)
        static_assert(offsetof(Waveformatextensible, channel_mask) == 20);
        static_assert(sizeof(Waveformatextensible) == 40);

        // SpatialAudioObjectRenderStreamActivationParams
        struct SpatialStreamParams
        {
            uint64_t object_format{}; // const WAVEFORMATEX*
            uint32_t static_object_type_mask{};
            uint32_t min_dynamic_object_count{};
            uint32_t max_dynamic_object_count{};
            uint32_t category{};
            uint64_t event_handle{};
            uint64_t notify_object{};
        };
        static_assert(offsetof(SpatialStreamParams, event_handle) == 24);
        static_assert(sizeof(SpatialStreamParams) == 40);

        // EDataFlow, DEVICE_STATE_*
        constexpr uint32_t kRender = 0;
        constexpr uint32_t kAllFlows = 2;
        constexpr uint32_t kDeviceStateActive = 0x1;

        constexpr uint32_t kFacilityAudclnt = 0x889;
        constexpr Hresult audclntError(uint32_t code)
        {
            return static_cast<Hresult>(0x80000000u | (kFacilityAudclnt << 16) | code);
        }
        constexpr Hresult kHrUnsupportedFormat = audclntError(0x008);
        constexpr Hresult kHrSpatialOutOfOrder = audclntError(0x101);
        constexpr Hresult kHrSpatialNoMoreObjects = audclntError(0x103);
        constexpr Hresult kHrSpatialStaticObjectNotAvailable = audclntError(0x10b);
        constexpr Hresult kHrSpatialObjectAlreadyActive = audclntError(0x10c);
        constexpr Hresult kHrNotFound = static_cast<Hresult>(0x80070490); // HRESULT_FROM_WIN32(ERROR_NOT_FOUND)

        // AudioObjectType: the bits of the 7.1.4 bed this endpoint renders natively. Dynamic is 0x1.
        constexpr uint32_t kObjectTypeDynamic = 0x1;
        constexpr uint32_t kNativeStaticMask = 0x1FFE; // FrontLeft .. TopBackRight
        constexpr uint32_t kAllStaticMask = 0x3FFFE;   // .. BackCenter

        // Spatial sound renders 10 ms passes of 48 kHz float mono objects.
        constexpr uint32_t kSampleRate = 48000;
        constexpr uint32_t kFramesPerPass = kSampleRate / 100;
        constexpr std::chrono::microseconds kPassPeriod{10000};
        constexpr int64_t kDevicePeriod100ns = 100000;
        constexpr char16_t kDeviceId[] = u"{0.0.0.00000000}.{ame-hdmi-render}";
        constexpr char16_t kFriendlyName[] = u"Speakers (HDMI)";

        constexpr Waveformatex kObjectFormat{kWaveFormatIeeeFloat, 1, kSampleRate, kSampleRate * 4, 4, 32, 0};

        // Objects whose lifetime follows their reference count. `com` must stay the first member (guest code
        // reads the method table from the object's first word), so the type-specific delete is a plain pointer.
        struct Counted
        {
            HleObject com{};
            std::atomic<uint32_t> refs{1};
            void (*destroy)(Counted* self){};
        };

        template <typename T>
        T* makeObject(const uint64_t* vtable, const char* area)
        {
            auto* o = new T{};
            o->com.vtable = vtable;
            o->com.area = area;
            o->destroy = [](Counted* self) { delete static_cast<T*>(self); };
            return o;
        }

        uint32_t AME_WINABI counted_add_ref(Counted* self)
        {
            return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        uint32_t AME_WINABI counted_release(Counted* self)
        {
            const uint32_t left = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
            if (left == 0)
            {
                self->destroy(self);
            }
            return left;
        }

        template <const Guid&... Iids>
        Hresult AME_WINABI counted_query_interface(Counted* self, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            if (iid && (*iid == kIidUnknown || ((*iid == Iids) || ...)))
            {
                counted_add_ref(self);
                *out = self;
                return kHrOk;
            }
            *out = nullptr;
            return kHrNoInterface;
        }

        template <size_t N, const Guid&... Iids>
        std::array<uint64_t, N> makeCountedVtable()
        {
            auto t = makeVtable<N>();
            t[0] = entryAddr<&counted_query_interface<Iids...>>();
            t[1] = entryAddr<&counted_add_ref>();
            t[2] = entryAddr<&counted_release>();
            return t;
        }

        void* coTaskCopy(const void* data, size_t size)
        {
            // combase's CoTaskMemAlloc is the C heap, so the title's CoTaskMemFree releases these.
            void* p = std::malloc(size);
            if (p)
            {
                std::memcpy(p, data, size);
            }
            return p;
        }

        struct SpatialStream;

        using SetEventFn = int32_t(AME_WINABI*)(uint64_t handle);

        struct AudioClock
        {
            std::mutex mutex;
            std::condition_variable cv;
            std::vector<SpatialStream*> streams; // running; a stream leaves the list before it is deleted
            bool started{false};
            bool stop{false};
            bool exited{false};
            SetEventFn set_event{};
        };

        AudioClock& clock()
        {
            static AudioClock c;
            return c;
        }

        void clockRemove(SpatialStream* s);
        bool staticObjectPosition(uint32_t type, float& x, float& y, float& z);

        // ITU-R BS.775 / BS.2051 stereo downmix gains for static speaker bed channels.
        void staticDownmixGains(uint32_t type, float& left, float& right)
        {
            constexpr float kInvSqrt2 = 0.7071067811865475f; // -3 dB
            switch (type)
            {
            case 0x2: // FrontLeft
                left = 1.0f;
                right = 0.0f;
                return;
            case 0x4: // FrontRight
                left = 0.0f;
                right = 1.0f;
                return;
            case 0x8: // FrontCenter
                left = kInvSqrt2;
                right = kInvSqrt2;
                return;
            case 0x10: // LowFrequency (excluded per ITU-R BS.775)
                left = 0.0f;
                right = 0.0f;
                return;
            case 0x20:   // SideLeft
            case 0x80:   // BackLeft
            case 0x200:  // TopFrontLeft
            case 0x800:  // TopBackLeft
            case 0x2000: // BottomFrontLeft
            case 0x8000: // BottomBackLeft
                left = kInvSqrt2;
                right = 0.0f;
                return;
            case 0x40:    // SideRight
            case 0x100:   // BackRight
            case 0x400:   // TopFrontRight
            case 0x1000:  // TopBackRight
            case 0x4000:  // BottomFrontRight
            case 0x10000: // BottomBackRight
                left = 0.0f;
                right = kInvSqrt2;
                return;
            case 0x20000: // BackCenter
                left = 0.5f;
                right = 0.5f;
                return;
            default:
                left = 0.0f;
                right = 0.0f;
                return;
            }
        }

        float sanitizeSample(float s) noexcept
        {
            return std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
        }

        struct SpatialObject;

        struct SpatialStream : Counted
        {
            SpatialStreamParams params{};
            std::mutex mutex;
            uint32_t active_types{};               // static types with a live object
            std::vector<SpatialObject*> objects{}; // the live objects; each removes itself when deleted
            // The pass mix, planar so each object's contribution is a straight multiply-add over contiguous floats.
            alignas(32) std::array<float, kFramesPerPass> mix_left{};
            alignas(32) std::array<float, kFramesPerPass> mix_right{};
            std::vector<float> interleaved{};
            bool updating{false};                   // between BeginUpdatingAudioObjects and EndUpdatingAudioObjects
            bool running{false};

            ~SpatialStream()
            {
                clockRemove(this);
            }
        };

        struct SpatialObject : Counted
        {
            SpatialStream* stream{};
            uint32_t type{};
            float gain_left{};
            float gain_right{};
            float volume{1.0f};
            uint32_t valid_frames{kFramesPerPass};
            bool written{false}; // GetBuffer was called this pass
            alignas(32) std::array<float, kFramesPerPass> buffer{};

            ~SpatialObject()
            {
                {
                    std::lock_guard lock(stream->mutex);
                    stream->active_types &= ~type;
                    std::erase(stream->objects, this);
                }
                counted_release(stream);
            }
        };

        Hresult AME_WINABI object_get_buffer(SpatialObject* self, uint8_t** buffer, uint32_t* bytes)
        {
            if (!buffer || !bytes)
            {
                return kHrPointer;
            }
            std::lock_guard lock(self->stream->mutex);
            if (!self->stream->updating)
            {
                return kHrSpatialOutOfOrder;
            }
            self->written = true;
            self->valid_frames = kFramesPerPass;
            *buffer = reinterpret_cast<uint8_t*>(self->buffer.data());
            *bytes = static_cast<uint32_t>(sizeof(self->buffer));
            return kHrOk;
        }

        Hresult AME_WINABI object_set_end_of_stream(SpatialObject* self, uint32_t frames)
        {
            if (frames > kFramesPerPass)
            {
                return kHrInvalidArg;
            }
            std::lock_guard lock(self->stream->mutex);
            if (!self->stream->updating)
            {
                return kHrSpatialOutOfOrder;
            }
            self->valid_frames = frames;
            return kHrOk;
        }

        Hresult AME_WINABI object_is_active(SpatialObject* /*self*/, int32_t* active)
        {
            if (!active)
            {
                return kHrPointer;
            }
            *active = 1;
            return kHrOk;
        }

        Hresult AME_WINABI object_get_type(SpatialObject* self, uint32_t* type)
        {
            if (!type)
            {
                return kHrPointer;
            }
            *type = self->type;
            return kHrOk;
        }

        Hresult AME_WINABI object_set_position(SpatialObject* /*self*/, float /*x*/, float /*y*/, float /*z*/)
        {
            return kHrOk;
        }

        Hresult AME_WINABI object_set_volume(SpatialObject* self, float volume)
        {
            if (!std::isfinite(volume) || volume < 0.0f || volume > 1.0f)
            {
                return kHrInvalidArg;
            }
            std::lock_guard lock(self->stream->mutex);
            self->volume = volume;
            return kHrOk;
        }

        const uint64_t* objectVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<9, kIidSpatialAudioObjectBase, kIidSpatialAudioObject>();
                t[3] = entryAddr<&object_get_buffer>();
                t[4] = entryAddr<&object_set_end_of_stream>();
                t[5] = entryAddr<&object_is_active>();
                t[6] = entryAddr<&object_get_type>();
                t[7] = entryAddr<&object_set_position>();
                t[8] = entryAddr<&object_set_volume>();
                return t;
            }();
            return table.data();
        }

        Hresult AME_WINABI stream_get_available_dynamic_object_count(SpatialStream* /*self*/, uint32_t* count)
        {
            if (!count)
            {
                return kHrPointer;
            }
            *count = 0;
            return kHrOk;
        }

        Hresult AME_WINABI stream_get_service(SpatialStream* /*self*/, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            AME_LOG_WARN(kLog, "ISpatialAudioObjectRenderStream::GetService({%s}) is not supported",
                         iid ? formatGuid(*iid).c_str() : "null");
            return kHrNoInterface;
        }

        void clockAdd(SpatialStream* s);

        Hresult AME_WINABI stream_start(SpatialStream* self)
        {
            {
                std::lock_guard lock(self->mutex);
                if (self->running)
                {
                    return kHrOk;
                }
                self->running = true;
            }
            clockAdd(self);
            return kHrOk;
        }

        Hresult AME_WINABI stream_stop(SpatialStream* self)
        {
            {
                std::lock_guard lock(self->mutex);
                if (!self->running)
                {
                    return kHrOk;
                }
                self->running = false;
            }
            clockRemove(self);
            return kHrOk;
        }

        Hresult AME_WINABI stream_reset(SpatialStream* self)
        {
            std::lock_guard lock(self->mutex);
            self->updating = false;
            return kHrOk;
        }

        Hresult AME_WINABI stream_begin_updating(SpatialStream* self, uint32_t* dynamic_count, uint32_t* frames)
        {
            if (!dynamic_count || !frames)
            {
                return kHrPointer;
            }
            std::lock_guard lock(self->mutex);
            if (self->updating)
            {
                return kHrSpatialOutOfOrder;
            }
            self->updating = true;
            *dynamic_count = 0;
            *frames = kFramesPerPass;
            return kHrOk;
        }

        // AME_AUDIO_CAPTURE=<file.wav>: every pass's stereo mix as 48 kHz float, with or without a host device.
        // The header is rewritten after each pass so a killed run still leaves a valid file.
        class EndpointCapture
        {
          public:
            static EndpointCapture* get()
            {
                static EndpointCapture* c = [] {
                    const std::string& path = ame::config().xbox.audio_capture;
                    return path.empty() ? nullptr : new EndpointCapture(path.c_str());
                }();
                return c && c->file_ ? c : nullptr;
            }

            void write(const float* left, const float* right, uint32_t frames)
            {
                std::lock_guard lock(mutex_);
                buf_.resize(size_t{frames} * 2);
                for (uint32_t i = 0; i < frames; ++i)
                {
                    buf_[2 * i] = left[i];
                    buf_[2 * i + 1] = right[i];
                }
                std::fseek(file_, 0, SEEK_END);
                std::fwrite(buf_.data(), sizeof(float), buf_.size(), file_);
                bytes_ += static_cast<uint32_t>(buf_.size() * sizeof(float));
                writeHeader();
            }

          private:
            explicit EndpointCapture(const char* path)
                : file_(std::fopen(path, "wb"))
            {
                if (file_)
                {
                    writeHeader();
                    AME_LOG_INFO("audio", "capturing the endpoint mix to %s", path);
                }
            }

            void writeHeader()
            {
                const auto h = wavHeader(kWaveFormatIeeeFloat, 2, kSampleRate, 32, bytes_);
                std::fseek(file_, 0, SEEK_SET);
                std::fwrite(h.data(), 1, h.size(), file_);
                std::fflush(file_);
            }

            std::FILE* file_;
            std::mutex mutex_{};
            std::vector<float> buf_{};
            uint32_t bytes_{0};
        };

        // Pans the objects written this pass into the host output's channels (front pair; others get nothing).
        // Called with the stream locked.
        void mixPass(SpatialStream& s)
        {
            platform::HostAudioOutput* out = environment().audio;
            EndpointCapture* capture = EndpointCapture::get();
            if (!out && !capture)
            {
                for (SpatialObject* o : s.objects)
                {
                    o->written = false;
                }
                return;
            }
            float* __restrict left = s.mix_left.data();
            float* __restrict right = s.mix_right.data();
            s.mix_left.fill(0.0f);
            s.mix_right.fill(0.0f);
            for (SpatialObject* o : s.objects)
            {
                if (!o->written)
                {
                    continue;
                }
                o->written = false;
                const float* __restrict in = o->buffer.data();
                const float gl = o->gain_left * o->volume;
                const float gr = o->gain_right * o->volume;
                const uint32_t n = std::min(o->valid_frames, kFramesPerPass);
                if (gl == 0.0f && gr == 0.0f)
                {
                    continue;
                }
                for (uint32_t i = 0; i < n; ++i)
                {
                    left[i] += in[i] * gl;
                    right[i] += in[i] * gr;
                }
            }
            if (capture)
            {
                capture->write(left, right, kFramesPerPass);
            }
            // The pass clock and the device clock drift apart; drop a pass rather than let latency build up.
            if (!out || out->queuedFrames() > 10 * kFramesPerPass)
            {
                return;
            }
            const uint32_t channels = out->format().channels;
            s.interleaved.resize(size_t{kFramesPerPass} * channels);
            float* __restrict dst = s.interleaved.data();
            if (channels == 2)
            {
                for (uint32_t i = 0; i < kFramesPerPass; ++i)
                {
                    dst[2 * i] = sanitizeSample(left[i]);
                    dst[2 * i + 1] = sanitizeSample(right[i]);
                }
            }
            else
            {
                // Mono or more than stereo: the pair goes to the first channels, the rest stay silent.
                std::fill(s.interleaved.begin(), s.interleaved.end(), 0.0f);
                for (uint32_t i = 0; i < kFramesPerPass; ++i)
                {
                    if (channels == 1)
                    {
                        dst[i] = sanitizeSample((left[i] + right[i]) * 0.5f);
                    }
                    else
                    {
                        dst[i * channels] = sanitizeSample(left[i]);
                        dst[i * channels + 1] = sanitizeSample(right[i]);
                    }
                }
            }
            out->write(dst, kFramesPerPass);
        }

        Hresult AME_WINABI stream_end_updating(SpatialStream* self)
        {
            std::lock_guard lock(self->mutex);
            if (!self->updating)
            {
                return kHrSpatialOutOfOrder;
            }
            self->updating = false;
            mixPass(*self);
            return kHrOk;
        }

        Hresult AME_WINABI stream_activate_object(SpatialStream* self, uint32_t type, SpatialObject** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (type == kObjectTypeDynamic)
            {
                return kHrSpatialNoMoreObjects;
            }
            if (type == 0 || (type & (type - 1)) != 0 || (type & self->params.static_object_type_mask) == 0)
            {
                return kHrSpatialStaticObjectNotAvailable;
            }
            {
                std::lock_guard lock(self->mutex);
                if ((self->active_types & type) != 0)
                {
                    return kHrSpatialObjectAlreadyActive;
                }
                self->active_types |= type;
            }
            auto* o = makeObject<SpatialObject>(objectVtable(), "ISpatialAudioObject");
            counted_add_ref(self);
            o->stream = self;
            o->type = type;
            staticDownmixGains(type, o->gain_left, o->gain_right);
            {
                std::lock_guard lock(self->mutex);
                self->objects.push_back(o);
            }
            *out = o;
            return kHrOk;
        }

        const uint64_t* streamVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<11, kIidSpatialAudioObjectRenderStreamBase,
                                             kIidSpatialAudioObjectRenderStream>();
                t[3] = entryAddr<&stream_get_available_dynamic_object_count>();
                t[4] = entryAddr<&stream_get_service>();
                t[5] = entryAddr<&stream_start>();
                t[6] = entryAddr<&stream_stop>();
                t[7] = entryAddr<&stream_reset>();
                t[8] = entryAddr<&stream_begin_updating>();
                t[9] = entryAddr<&stream_end_updating>();
                t[10] = entryAddr<&stream_activate_object>();
                return t;
            }();
            return table.data();
        }

        // A pass of silence for the host output and the capture in place of the title's while guest time is paused:
        // the device stays fed and the title renders no pass, so its audio does not advance.
        void silentPass()
        {
            static const std::array<float, kFramesPerPass> silence{};
            if (EndpointCapture* capture = EndpointCapture::get())
            {
                capture->write(silence.data(), silence.data(), kFramesPerPass);
            }
            platform::HostAudioOutput* out = environment().audio;
            if (!out || out->queuedFrames() > 10 * kFramesPerPass)
            {
                return;
            }
            const std::vector<float> frames(size_t{kFramesPerPass} * out->format().channels, 0.0f);
            out->write(frames.data(), kFramesPerPass);
        }

        uint64_t AME_WINABI clockMainImpl()
        {
            auto& c = clock();
            std::unique_lock lock(c.mutex);
            auto next = std::chrono::steady_clock::now() + kPassPeriod;
            while (!c.stop)
            {
                if (c.streams.empty())
                {
                    c.cv.wait(lock);
                    next = std::chrono::steady_clock::now() + kPassPeriod;
                    continue;
                }
                if (c.cv.wait_until(lock, next, [&] { return c.stop; }))
                {
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                next += kPassPeriod;
                if (next < now)
                {
                    // Fell behind (debugger, host stall): skip the missed passes rather than bursting them.
                    next = now + kPassPeriod;
                }
                if (nt::guestTimeline().paused())
                {
                    lock.unlock();
                    silentPass();
                    lock.lock();
                    continue;
                }
                std::vector<uint64_t> events;
                events.reserve(c.streams.size());
                for (SpatialStream* s : c.streams)
                {
                    events.push_back(s->params.event_handle);
                }
                lock.unlock();
                for (uint64_t e : events)
                {
                    callGuest(c.set_event, e);
                }
                lock.lock();
            }
            c.exited = true;
            c.cv.notify_all();
            return 0;
        }

        // Started through start_guest_thread (kernelbase!SetEvent needs a guest thread), so it enters with
        // syscall interception armed.
        uint64_t AME_WINABI clockMain(void* /*arg*/)
        {
            platform::SudAllowScope host{};
            return clockMainImpl();
        }

        void clockAdd(SpatialStream* s)
        {
            auto& c = clock();
            std::lock_guard lock(c.mutex);
            if (!c.started)
            {
                const auto& env = environment();
                c.set_event = reinterpret_cast<SetEventFn>(
                    env.resolve_guest_export ? env.resolve_guest_export("kernelbase.dll", "SetEvent") : 0);
                if (!c.set_event || !env.start_guest_thread || !env.start_guest_thread(&clockMain, nullptr))
                {
                    AME_LOG_WARN(kLog, "cannot start the audio clock thread; object stream events never fire");
                    return;
                }
                c.started = true;
            }
            c.streams.push_back(s);
            c.cv.notify_all();
        }

        void clockRemove(SpatialStream* s)
        {
            auto& c = clock();
            std::lock_guard lock(c.mutex);
            std::erase(c.streams, s);
        }

        struct FormatEnumerator : Counted
        {
        };

        Hresult AME_WINABI format_enum_get_count(FormatEnumerator* /*self*/, uint32_t* count)
        {
            if (!count)
            {
                return kHrPointer;
            }
            *count = 1;
            return kHrOk;
        }

        Hresult AME_WINABI format_enum_get_format(FormatEnumerator* /*self*/, uint32_t index,
                                                  const Waveformatex** format)
        {
            if (!format)
            {
                return kHrPointer;
            }
            if (index != 0)
            {
                *format = nullptr;
                return kHrInvalidArg;
            }
            // Not freed by the caller. Static, because titles pass it on to ActivateSpatialAudioStream.
            *format = &kObjectFormat;
            return kHrOk;
        }

        const uint64_t* formatEnumVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<5, kIidAudioFormatEnumerator>();
                t[3] = entryAddr<&format_enum_get_count>();
                t[4] = entryAddr<&format_enum_get_format>();
                return t;
            }();
            return table.data();
        }

        bool isObjectFormat(const Waveformatex* f)
        {
            if (!f || f->channels != 1 || f->samples_per_sec != kSampleRate || f->bits_per_sample != 32)
            {
                return false;
            }
            if (f->format_tag == kWaveFormatIeeeFloat)
            {
                return true;
            }
            const auto* ext = reinterpret_cast<const Waveformatextensible*>(f);
            return f->format_tag == kWaveFormatExtensible && f->cb_size >= 22 && ext->sub_format == kSubtypeIeeeFloat;
        }

        // Unit vectors (x right, y up, -z forward) at the ITU-R BS.2051 7.1.4 angles.
        bool staticObjectPosition(uint32_t type, float& x, float& y, float& z)
        {
            struct Placement
            {
                uint32_t type;
                float azimuth;   // degrees, positive to the left
                float elevation; // degrees
            };
            static constexpr Placement kPlacements[] = {
                {0x2, 30, 0},       {0x4, -30, 0},      {0x8, 0, 0},     {0x10, 0, -30},  {0x20, 90, 0},
                {0x40, -90, 0},     {0x80, 135, 0},     {0x100, -135, 0}, {0x200, 45, 45}, {0x400, -45, 45},
                {0x800, 135, 45},   {0x1000, -135, 45}, {0x2000, 45, -45}, {0x4000, -45, -45}, {0x8000, 135, -45},
                {0x10000, -135, -45}, {0x20000, 180, 0},
            };
            for (const auto& p : kPlacements)
            {
                if (p.type == type)
                {
                    constexpr float kDeg = 3.14159265358979f / 180.0f;
                    const float az = p.azimuth * kDeg;
                    const float el = p.elevation * kDeg;
                    x = -std::sin(az) * std::cos(el);
                    y = std::sin(el);
                    z = -std::cos(az) * std::cos(el);
                    return true;
                }
            }
            return false;
        }

        Hresult AME_WINABI spatial_get_static_object_position(Counted* /*self*/, uint32_t type, float* x, float* y,
                                                              float* z)
        {
            if (!x || !y || !z)
            {
                return kHrPointer;
            }
            return staticObjectPosition(type, *x, *y, *z) ? kHrOk : kHrInvalidArg;
        }

        Hresult AME_WINABI spatialGetNativeStaticObjectTypeMask(Counted* /*self*/, uint32_t* mask)
        {
            if (!mask)
            {
                return kHrPointer;
            }
            *mask = kNativeStaticMask;
            return kHrOk;
        }

        Hresult AME_WINABI spatial_get_max_dynamic_object_count(Counted* /*self*/, uint32_t* count)
        {
            if (!count)
            {
                return kHrPointer;
            }
            *count = 0;
            return kHrOk;
        }

        Hresult AME_WINABI spatial_get_format_enumerator(Counted* /*self*/, FormatEnumerator** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = makeObject<FormatEnumerator>(formatEnumVtable(), "IAudioFormatEnumerator");
            return kHrOk;
        }

        Hresult AME_WINABI spatial_get_max_frame_count(Counted* /*self*/, const Waveformatex* format, uint32_t* count)
        {
            if (!count)
            {
                return kHrPointer;
            }
            if (!isObjectFormat(format))
            {
                return kHrUnsupportedFormat;
            }
            *count = kFramesPerPass;
            return kHrOk;
        }

        Hresult AME_WINABI spatial_is_format_supported(Counted* /*self*/, const Waveformatex* format)
        {
            return isObjectFormat(format) ? kHrOk : kHrUnsupportedFormat;
        }

        Hresult AME_WINABI spatial_is_stream_available(Counted* /*self*/, const Guid* stream_iid,
                                                       const nt::Propvariant64* /*info*/)
        {
            if (!stream_iid)
            {
                return kHrPointer;
            }
            return *stream_iid == kIidSpatialAudioObjectRenderStream ? kHrOk : kHrNoInterface;
        }

        Hresult AME_WINABI spatial_activate_stream(Counted* /*self*/, const nt::Propvariant64* activation,
                                                   const Guid* iid, SpatialStream** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (!activation || activation->vt != nt::kVtBlob || activation->blob.size < sizeof(SpatialStreamParams) ||
                activation->blob.data == 0 || !iid)
            {
                return kHrInvalidArg;
            }
            if (!(*iid == kIidUnknown || *iid == kIidSpatialAudioObjectRenderStreamBase ||
                  *iid == kIidSpatialAudioObjectRenderStream))
            {
                AME_LOG_WARN(kLog, "ActivateSpatialAudioStream: stream interface {%s} is not supported",
                             formatGuid(*iid).c_str());
                return kHrNoInterface;
            }
            SpatialStreamParams params{};
            std::memcpy(&params, reinterpret_cast<const void*>(activation->blob.data), sizeof(params));
            if (!isObjectFormat(reinterpret_cast<const Waveformatex*>(params.object_format)))
            {
                return kHrUnsupportedFormat;
            }
            if (params.event_handle == 0 || (params.static_object_type_mask & ~kAllStaticMask & ~kObjectTypeDynamic) != 0 ||
                params.min_dynamic_object_count > params.max_dynamic_object_count)
            {
                return kHrInvalidArg;
            }
            if (params.min_dynamic_object_count != 0)
            {
                return kHrSpatialNoMoreObjects;
            }
            auto* s = makeObject<SpatialStream>(streamVtable(), "ISpatialAudioObjectRenderStream");
            s->params = params;
            AME_LOG_INFO(kLog, "spatial object stream: static mask 0x%X, dynamic objects %u..%u, category %u",
                         params.static_object_type_mask, params.min_dynamic_object_count,
                         params.max_dynamic_object_count, params.category);
            // GTA 6 never calls Start: it waits on the event right after activation, so the stream runs from here.
            stream_start(s);
            *out = s;
            return kHrOk;
        }

        const uint64_t* spatialClientVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<11, kIidSpatialAudioClient>();
                t[3] = entryAddr<&spatial_get_static_object_position>();
                t[4] = entryAddr<&spatialGetNativeStaticObjectTypeMask>();
                t[5] = entryAddr<&spatial_get_max_dynamic_object_count>();
                t[6] = entryAddr<&spatial_get_format_enumerator>();
                t[7] = entryAddr<&spatial_get_max_frame_count>();
                t[8] = entryAddr<&spatial_is_format_supported>();
                t[9] = entryAddr<&spatial_is_stream_available>();
                t[10] = entryAddr<&spatial_activate_stream>();
                return t;
            }();
            return table.data();
        }

        Hresult AME_WINABI audio_client_get_mix_format(Counted* /*self*/, Waveformatex** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            Waveformatextensible f{};
            f.format = {kWaveFormatExtensible, 2, kSampleRate, kSampleRate * 8, 8, 32, 22};
            f.valid_bits_per_sample = 32;
            f.channel_mask = 0x3; // SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
            f.sub_format = kSubtypeIeeeFloat;
            *out = static_cast<Waveformatex*>(coTaskCopy(&f, sizeof(f)));
            return *out ? kHrOk : kHrOutOfMemory;
        }

        Hresult AME_WINABI audio_client_get_device_period(Counted* /*self*/, int64_t* default_period, int64_t* minimum)
        {
            if (!default_period && !minimum)
            {
                return kHrPointer;
            }
            if (default_period)
            {
                *default_period = kDevicePeriod100ns;
            }
            if (minimum)
            {
                *minimum = kDevicePeriod100ns;
            }
            return kHrOk;
        }

        const uint64_t* audioClientVtable()
        {
            // IAudioClient: Initialize, GetBufferSize, GetStreamLatency, GetCurrentPadding, IsFormatSupported,
            // GetMixFormat, GetDevicePeriod, Start, Stop, Reset, SetEventHandle, GetService. Shared-mode streams are
            // not implemented; their slots log.
            static const auto table = [] {
                auto t = makeCountedVtable<15, kIidAudioClient>();
                t[8] = entryAddr<&audio_client_get_mix_format>();
                t[9] = entryAddr<&audio_client_get_device_period>();
                return t;
            }();
            return table.data();
        }

        Hresult AME_WINABI props_get_count(Counted* /*self*/, uint32_t* count)
        {
            if (!count)
            {
                return kHrPointer;
            }
            *count = static_cast<uint32_t>(kPropertyKeys.size());
            return kHrOk;
        }

        Hresult AME_WINABI props_get_at(Counted* /*self*/, uint32_t index, PropertyKey* key)
        {
            if (!key)
            {
                return kHrPointer;
            }
            if (index >= kPropertyKeys.size())
            {
                return kHrInvalidArg;
            }
            *key = kPropertyKeys[index];
            return kHrOk;
        }

        Hresult AME_WINABI props_get_value(Counted* /*self*/, const PropertyKey* key, nt::Propvariant64* value)
        {
            if (!key || !value)
            {
                return kHrPointer;
            }
            *value = nt::Propvariant64{};
            if (*key == kPkeyFormFactor)
            {
                value->vt = nt::kVtUi4;
                value->ulong_value = kFormFactorDigitalAudioDisplayDevice;
            }
            else if (*key == kPkeyFriendlyName)
            {
                void* copy = coTaskCopy(kFriendlyName, sizeof(kFriendlyName));
                if (!copy)
                {
                    return kHrOutOfMemory;
                }
                value->vt = nt::kVtLpwstr;
                value->pointer = reinterpret_cast<uint64_t>(copy);
            }
            // Unknown keys are VT_EMPTY with S_OK (IPropertyStore::GetValue).
            return kHrOk;
        }

        const uint64_t* propsVtable()
        {
            // IPropertyStore: GetCount, GetAt, GetValue, SetValue, Commit. The endpoint store is read-only.
            static const auto table = [] {
                auto t = makeCountedVtable<8, kIidPropertyStore>();
                t[3] = entryAddr<&props_get_count>();
                t[4] = entryAddr<&props_get_at>();
                t[5] = entryAddr<&props_get_value>();
                return t;
            }();
            return table.data();
        }

        Hresult AME_WINABI device_activate(Counted* /*self*/, const Guid* iid, uint32_t /*context*/,
                                           const nt::Propvariant64* /*params*/, void** out)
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
            if (*iid == kIidAudioClient)
            {
                *out = makeObject<Counted>(audioClientVtable(), "IAudioClient");
                return kHrOk;
            }
            if (*iid == kIidSpatialAudioClient)
            {
                *out = makeObject<Counted>(spatialClientVtable(), "ISpatialAudioClient");
                return kHrOk;
            }
            AME_LOG_WARN(kLog, "IMMDevice::Activate: interface {%s} is not supported", formatGuid(*iid).c_str());
            return kHrNoInterface;
        }

        Hresult AME_WINABI device_open_property_store(Counted* /*self*/, uint32_t /*access*/, Counted** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = makeObject<Counted>(propsVtable(), "IPropertyStore");
            return kHrOk;
        }

        Hresult AME_WINABI device_get_id(Counted* /*self*/, char16_t** id)
        {
            if (!id)
            {
                return kHrPointer;
            }
            *id = static_cast<char16_t*>(coTaskCopy(kDeviceId, sizeof(kDeviceId)));
            return *id ? kHrOk : kHrOutOfMemory;
        }

        Hresult AME_WINABI device_get_state(Counted* /*self*/, uint32_t* state)
        {
            if (!state)
            {
                return kHrPointer;
            }
            *state = kDeviceStateActive;
            return kHrOk;
        }

        const uint64_t* deviceVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<7, kIidMmDevice>();
                t[3] = entryAddr<&device_activate>();
                t[4] = entryAddr<&device_open_property_store>();
                t[5] = entryAddr<&device_get_id>();
                t[6] = entryAddr<&device_get_state>();
                return t;
            }();
            return table.data();
        }

        Counted* newDevice()
        {
            return makeObject<Counted>(deviceVtable(), "IMMDevice");
        }

        struct DeviceCollection : Counted
        {
            uint32_t count{};
        };

        Hresult AME_WINABI collection_get_count(DeviceCollection* self, uint32_t* count)
        {
            if (!count)
            {
                return kHrPointer;
            }
            *count = self->count;
            return kHrOk;
        }

        Hresult AME_WINABI collection_item(DeviceCollection* self, uint32_t index, Counted** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (index >= self->count)
            {
                return kHrInvalidArg;
            }
            *out = newDevice();
            return kHrOk;
        }

        const uint64_t* collectionVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<5, kIidMmDeviceCollection>();
                t[3] = entryAddr<&collection_get_count>();
                t[4] = entryAddr<&collection_item>();
                return t;
            }();
            return table.data();
        }

        Hresult AME_WINABI enum_audio_endpoints(Counted* /*self*/, uint32_t flow, uint32_t state_mask,
                                                DeviceCollection** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            if (flow > kAllFlows || state_mask == 0 || state_mask > 0xF)
            {
                *out = nullptr;
                return kHrInvalidArg;
            }
            auto* c = makeObject<DeviceCollection>(collectionVtable(), "IMMDeviceCollection");
            c->count = (flow == kRender || flow == kAllFlows) && (state_mask & kDeviceStateActive) ? 1 : 0;
            *out = c;
            return kHrOk;
        }

        Hresult AME_WINABI enum_get_default_audio_endpoint(Counted* /*self*/, uint32_t flow, uint32_t /*role*/,
                                                           Counted** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (flow != kRender)
            {
                return kHrNotFound; // no capture endpoint
            }
            *out = newDevice();
            return kHrOk;
        }

        Hresult AME_WINABI enum_get_device(Counted* /*self*/, const char16_t* id, Counted** out)
        {
            if (!out || !id)
            {
                return kHrPointer;
            }
            *out = nullptr;
            if (std::u16string_view(id) != kDeviceId)
            {
                return kHrNotFound;
            }
            *out = newDevice();
            return kHrOk;
        }

        // The endpoint never changes, so notification clients are accepted and never called.
        Hresult AME_WINABI enum_register_notification(Counted* /*self*/, void* client)
        {
            return client ? kHrOk : kHrPointer;
        }

        const uint64_t* enumeratorVtable()
        {
            static const auto table = [] {
                auto t = makeCountedVtable<8, kIidMmDeviceEnumerator>();
                t[3] = entryAddr<&enum_audio_endpoints>();
                t[4] = entryAddr<&enum_get_default_audio_endpoint>();
                t[5] = entryAddr<&enum_get_device>();
                t[6] = entryAddr<&enum_register_notification>();
                t[7] = entryAddr<&enum_register_notification>(); // UnregisterEndpointNotificationCallback
                return t;
            }();
            return table.data();
        }
    } // namespace

    Hresult mmdevapiCreateInstance(const Guid& clsid, const Guid& iid, void** out)
    {
        if (!(clsid == kClsidMmDeviceEnumerator))
        {
            return kHrClassNotRegistered;
        }
        auto* e = makeObject<Counted>(enumeratorVtable(), "IMMDeviceEnumerator");
        const Hresult hr = counted_query_interface<kIidMmDeviceEnumerator>(e, &iid, out);
        counted_release(e);
        return hr;
    }

    void mmdevapiShutdown() noexcept
    {
        auto& c = clock();
        std::unique_lock lock(c.mutex);
        if (!c.started)
        {
            return;
        }
        c.stop = true;
        c.cv.notify_all();
        if (!c.cv.wait_for(lock, std::chrono::seconds(2), [&] { return c.exited; }))
        {
            AME_LOG_WARN(kLog, "audio clock thread did not stop within 2 s");
            return;
        }
        c.started = false;
        c.stop = false;
        c.exited = false;
        c.set_event = nullptr;
        c.streams.clear();
    }
} // namespace ame::xbox
