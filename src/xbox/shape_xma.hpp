#pragma once

// SHAPE XMA contexts (shapexmacontext.h): the XMA decoder block as the ACP drives it, one audio frame at a time.

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace ame::xbox::shape
{
    using ApuAddress = uint32_t;

    // SHAPE_XMA_CONTEXT. Every bitfield group fills its UINT32 exactly, so the layout does not depend on how the
    // compiler packs fields across units (test_xma2 checks the bit positions).
    struct XmaContext
    {
        uint32_t size_read0 : 12;
        uint32_t num_loops : 8;
        uint32_t valid_buffer : 2;
        uint32_t size_write : 5;
        uint32_t offset_write : 5;
        uint32_t size_read1 : 12;
        uint32_t loop_subframe_end : 2;
        uint32_t : 3;
        uint32_t loop_subframe_skip : 3;
        uint32_t num_subframes_to_decode : 4;
        uint32_t num_subframes_to_skip : 3;
        uint32_t sample_rate : 2;
        uint32_t num_channels : 1;
        uint32_t : 1;
        uint32_t valid_write : 1;
        uint32_t offset_read : 26;
        uint32_t error_status : 5;
        uint32_t error_set : 1;
        uint32_t loop_start_offset : 26;
        uint32_t parser_error_status : 5;
        uint32_t parser_error_set : 1;
        uint32_t loop_end_offset : 26;
        uint32_t packet_metadata : 5;
        uint32_t current_buffer : 1;
        ApuAddress ptr_read0;
        ApuAddress ptr_read1;
        ApuAddress ptr_write;
        ApuAddress ptr_overlap_add;
        uint32_t write_buffer_offset_read : 5;
        uint32_t : 25;
        uint32_t stop_when_done : 1;
        uint32_t interrupt_when_done : 1;
        uint32_t reserved[6];
    };
    static_assert(sizeof(XmaContext) == 64);

    // SHAPE_XMA_UPDATE_* (ACP_COMMAND_TYPE_UPDATE_XMA_CONTEXT masks)
    constexpr uint32_t kXmaUpdateSizeRead0 = 0x00000001;
    constexpr uint32_t kXmaUpdateSizeRead1 = 0x00000002;
    constexpr uint32_t kXmaUpdateNumLoops = 0x00000004;
    constexpr uint32_t kXmaUpdateValidBuffer = 0x00000008;
    constexpr uint32_t kXmaUpdateValidBuffer0 = 0x00000010;
    constexpr uint32_t kXmaUpdateValidBuffer1 = 0x00000020;
    constexpr uint32_t kXmaUpdateSizeWrite = 0x00000040;
    constexpr uint32_t kXmaUpdateLoopSubframeEnd = 0x00000080;
    constexpr uint32_t kXmaUpdateLoopSubframeSkip = 0x00000100;
    constexpr uint32_t kXmaUpdateNumSubframesToDecode = 0x00000200;
    constexpr uint32_t kXmaUpdateNumSubframesToSkip = 0x00000400;
    constexpr uint32_t kXmaUpdateSampleRate = 0x00000800;
    constexpr uint32_t kXmaUpdateNumChannels = 0x00001000;
    constexpr uint32_t kXmaUpdateValidWrite = 0x00002000;
    constexpr uint32_t kXmaUpdateOffsetRead = 0x00004000;
    constexpr uint32_t kXmaUpdateLoopStartOffset = 0x00008000;
    constexpr uint32_t kXmaUpdateLoopEndOffset = 0x00010000;
    constexpr uint32_t kXmaUpdatePacketMetadata = 0x00020000;
    constexpr uint32_t kXmaUpdateCurrentBuffer = 0x00040000;
    constexpr uint32_t kXmaUpdatePtrRead0 = 0x00080000;
    constexpr uint32_t kXmaUpdatePtrRead1 = 0x00100000;
    constexpr uint32_t kXmaUpdatePtrWrite = 0x00200000;
    constexpr uint32_t kXmaUpdatePtrOverlapAdd = 0x00400000;
    constexpr uint32_t kXmaUpdateWriteBufferOffsetRead = 0x00800000;
    constexpr uint32_t kXmaUpdateOffsetWrite = 0x01000000;

    // SHAPE_XMA_ERROR_STATUS_*
    constexpr uint32_t kXmaErrorWriteBufferInvalid = 1;
    constexpr uint32_t kXmaErrorInsufficientWriteSpace = 2;
    constexpr uint32_t kXmaErrorReadBufferInvalid = 4;
    constexpr uint32_t kXmaErrorFrameCrossesInvalidReadBuffer = 8;
    constexpr uint32_t kXmaErrorFrameCrossesBothReadBuffers = 16;

    // SHAPE_XMA_PARSER_ERROR_STATUS_*
    constexpr uint32_t kXmaParserErrorBitstreamCorruption = 4;

    constexpr uint32_t kXmaMaxContexts = 512; // SHAPE_NUM_XMA_HW_CONTEXTS
    constexpr uint32_t kXmaInfiniteLoopCount = 255;
    constexpr uint32_t kXmaSubframeSamples = 128;
    constexpr uint32_t kXmaOutputBlockBytes = 256;
    constexpr uint32_t kXmaInputBlockBytes = 2048;

#pragma pack(push, 1)
    // ACP_COMMAND_UPDATE_XMA_CONTEXT_ENTRY
    struct XmaUpdateEntry
    {
        uint32_t context_index;
        ApuAddress ptr_read0;
        ApuAddress ptr_read1;
        uint16_t size_read0;
        uint16_t size_read1;
        uint16_t write_buffer_offset_read;
        uint16_t valid_buffer; // OR'd into the context
    };
#pragma pack(pop)
    static_assert(sizeof(XmaUpdateEntry) == 20);

    // Every enabled context decodes up to numSubframesToDecode subframes per audio frame into its output ring
    // (16-bit samples; stereo is interleaved L/R in memory per SHAPE SRC/XMA layout) while it has room,
    // consuming 2 KB packets from input buffer 0 then 1 and honouring hardware loop points.
    // The caller holds mutex() around every call.
    class XmaEngine
    {
      public:
        // Host pointer for `size` bytes at an APU address, or null.
        using MemoryFn = std::function<uint8_t*(ApuAddress address, uint32_t size)>;

        XmaEngine(XmaContext* contexts, uint32_t count, MemoryFn memory);
        ~XmaEngine();

        std::mutex& mutex()
        {
            return mutex_;
        }
        uint32_t count() const
        {
            return count_;
        }

        void setEnabled(uint32_t index, bool enabled);
        void disableAll();
        bool enabled(uint32_t index) const;
        // ACP_COMMAND_UPDATE_XMA_CONTEXT: the fields `mask` selects, copied from `from`.
        void update(uint32_t index, uint32_t mask, const XmaContext& from);
        void update(const XmaUpdateEntry& entry);
        // ACP_COMMAND_UPDATE_XMA_READ_BUFFER
        void updateReadBuffer(uint32_t index, uint32_t buffer, uint32_t size_blocks, bool change_size,
                                bool change_address, ApuAddress address);
        // ACP_COMMAND_INCREMENT_XMA_WRITE_BUFFER_OFFSET_READ
        void incrementOutputRead(uint32_t index, uint32_t blocks);
        // One audio frame of decoding over every enabled context.
        void processFrame();

      private:
        struct Voice;
        bool pullFrame(XmaContext& c, Voice& v);
        void process(uint32_t index);

        std::mutex mutex_{};
        XmaContext* contexts_;
        uint32_t count_;
        MemoryFn memory_;
        std::vector<std::unique_ptr<Voice>> voices_;
    };
} // namespace ame::xbox::shape
