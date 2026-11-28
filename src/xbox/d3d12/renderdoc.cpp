#include "xbox/d3d12/renderdoc.hpp"

#include "common/log.hpp"
#include "platform/host_library.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>

namespace ame::xbox::d3d12
{
    namespace
    {
        // RENDERDOC_API_1_6_0 (renderdoc_app.h): a table of 27 function pointers; only these are called.
        struct RenderdocApi
        {
            void* get_api_version;
            void* set_capture_option_u32;
            void* set_capture_option_f32;
            void* get_capture_option_u32;
            void* get_capture_option_f32;
            void* set_focus_toggle_keys;
            void* set_capture_keys;
            void* get_overlay_bits;
            void* mask_overlay_bits;
            void* remove_hooks;
            void (*unload_crash_handler)();
            void (*set_capture_file_path_template)(const char* path_template);
            void* get_capture_file_path_template;
            uint32_t (*get_num_captures)();
            void* get_capture;
            void* trigger_capture;
            uint32_t (*is_target_control_connected)();
            void* launch_replay_ui;
            void* set_active_window;
            void (*start_frame_capture)(void* device, void* window);
            uint32_t (*is_frame_capturing)();
            uint32_t (*end_frame_capture)(void* device, void* window);
            void* trigger_multi_frame_capture;
            void* set_capture_file_comments;
            void* discard_frame_capture;
            void* show_replay_ui;
            void* set_capture_title;
        };
        static_assert(sizeof(RenderdocApi) == 27 * sizeof(void*));
        static_assert(offsetof(RenderdocApi, start_frame_capture) == 19 * sizeof(void*));
        static_assert(offsetof(RenderdocApi, end_frame_capture) == 21 * sizeof(void*));

        constexpr int kApiVersion160 = 10600; // eRENDERDOC_API_Version_1_6_0
        using GetApiFn = int (*)(int version, void** api);

        struct State
        {
            std::mutex mutex{};
            RenderdocApi* api{nullptr};
            uint64_t first{0};     // AME_RENDERDOC_CAPTURE: first PresentX index to capture (0 = none)
            uint64_t count{1};
            bool capturing{false};
            uint32_t known_captures{0}; // captures RenderDoc has written, to notice UI-triggered ones
            bool ui_request{false};
        };

        State& rd()
        {
            static State s{};
            return s;
        }
    } // namespace

    bool renderdocLoad()
    {
        State& s = rd();
        std::lock_guard lock(s.mutex);
        if (s.api)
        {
            return true;
        }
        const char* where = std::getenv("AME_RENDERDOC");
        if (!where || !*where)
        {
            return false;
        }
        std::filesystem::path path(where);
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec))
        {
            // A build tree's bin/ directory has the library in ../lib.
            for (const auto& candidate : {path / "librenderdoc.so", path / ".." / "lib" / "librenderdoc.so",
                                          path / "renderdoc.dll"})
            {
                if (std::filesystem::exists(candidate, ec))
                {
                    path = candidate;
                    break;
                }
            }
        }
        // The capture layer is implicit and enabled by this variable; it must be set before the instance exists.
        platform::setHostEnvironment("ENABLE_VULKAN_RENDERDOC_CAPTURE", "1");
        std::string err;
        void* lib = platform::loadHostLibrary(path.string(), &err);
        auto get_api = reinterpret_cast<GetApiFn>(platform::hostLibrarySymbol(lib, "RENDERDOC_GetAPI"));
        void* api = nullptr;
        if (!get_api || get_api(kApiVersion160, &api) != 1 || !api)
        {
            AME_LOG_WARN("d3d12_xs", "AME_RENDERDOC: cannot load RenderDoc from %s: %s", path.string().c_str(),
                         err.empty() ? "no RENDERDOC_GetAPI 1.6" : err.c_str());
            return false;
        }
        s.api = static_cast<RenderdocApi*>(api);
        // Its crash handler would take the signals the runtime uses for guest exceptions.
        s.api->unload_crash_handler();
        // RenderDoc's default template lands in the temp dir; captures hold whole 4K targets and imported memory.
        if (const char* dir = std::getenv("AME_RENDERDOC_CAPTURE_DIR"); dir && *dir)
        {
            const std::string capture_template = (std::filesystem::path(dir) / "ame").string();
            s.api->set_capture_file_path_template(capture_template.c_str());
        }
        if (const char* frames = std::getenv("AME_RENDERDOC_CAPTURE"))
        {
            char* end = nullptr;
            s.first = std::strtoull(frames, &end, 10);
            if (end && *end == '+')
            {
                s.count = std::max<uint64_t>(1, std::strtoull(end + 1, nullptr, 10));
            }
        }
        AME_LOG_INFO("d3d12_xs", "RenderDoc loaded from %s (attach with qrenderdoc%s)", path.string().c_str(),
                     s.first ? ", AME_RENDERDOC_CAPTURE set" : "");
        return true;
    }

    void renderdocFrameBoundary(VkInstance instance, uint64_t present_index)
    {
        State& s = rd();
        std::lock_guard lock(s.mutex);
        if (!s.api || instance == VK_NULL_HANDLE)
        {
            return;
        }
        void* device = *reinterpret_cast<void**>(instance); // RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE
        if (s.capturing)
        {
            s.api->end_frame_capture(device, nullptr);
            s.capturing = false;
            s.known_captures = s.api->get_num_captures();
            AME_LOG_INFO("d3d12_xs", "RenderDoc: captured the render device's work up to PresentX %llu",
                         static_cast<unsigned long long>(present_index));
        }
        // "Capture Frame" in the UI captures the next present of a swapchain, which in relay mode is only the display
        // device's copy; when such a capture appears, the next frame is captured on the render device as well.
        const uint32_t captures = s.api->get_num_captures();
        if (captures != s.known_captures)
        {
            s.known_captures = captures;
            s.ui_request = true;
        }
        const bool scheduled = s.first && present_index >= s.first && present_index < s.first + s.count;
        if (scheduled || s.ui_request)
        {
            s.ui_request = false;
            s.api->start_frame_capture(device, nullptr);
            s.capturing = true;
        }
    }
} // namespace ame::xbox::d3d12
