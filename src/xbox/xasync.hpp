#pragma once

// XTaskQueue and XAsync as host functions with the guest ABI.

#include "xbox/hle_com.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace ame::xbox
{
    struct XasyncBlock;
    using XasyncCompletionRoutine = void(AME_WINABI*)(XasyncBlock* block);
    using XasyncWork = Hresult(AME_WINABI*)(XasyncBlock* block);

    // XAsyncBlock: the title owns it for the duration of the call.
    struct XasyncBlock
    {
        void* queue;
        void* context;
        XasyncCompletionRoutine callback;
        uint8_t internal[32];
    };
    static_assert(sizeof(XasyncBlock) == 56);

    enum class XasyncOp : uint32_t
    {
        begin,
        do_work,
        get_result,
        cancel,
        cleanup,
    };

    struct XasyncProviderData
    {
        XasyncBlock* async;
        size_t buffer_size;
        void* buffer;
        void* context;
    };

    using XasyncProvider = Hresult(AME_WINABI*)(XasyncOp op, const XasyncProviderData* data);

    enum class TaskQueueDispatchMode : uint32_t
    {
        manual,
        thread_pool,
        serialized_thread_pool,
        immediate,
    };

    enum class TaskQueuePort : uint32_t
    {
        work,
        completion,
    };

    using TaskQueueCallback = void(AME_WINABI*)(void* context, bool canceled);
    using TaskQueueMonitorCallback = void(AME_WINABI*)(void* context, void* queue, TaskQueuePort port);
    using TaskQueueTerminatedCallback = void(AME_WINABI*)(void* context);

    Hresult AME_WINABI xasyncBegin(XasyncBlock* block, void* context, const void* identity, const char* name,
                                    XasyncProvider provider);
    Hresult AME_WINABI xasyncSchedule(XasyncBlock* block, uint32_t delay_ms);
    void AME_WINABI xasyncComplete(XasyncBlock* block, Hresult result, size_t required_buffer_size);
    Hresult AME_WINABI xasyncGetStatus(XasyncBlock* block, bool wait);
    Hresult AME_WINABI xasyncGetResultSize(XasyncBlock* block, size_t* buffer_size);
    Hresult AME_WINABI xasyncGetResult(XasyncBlock* block, const void* identity, size_t buffer_size, void* buffer,
                                         size_t* buffer_used);
    void AME_WINABI xasyncCancel(XasyncBlock* block);
    Hresult AME_WINABI xasyncRun(XasyncBlock* block, XasyncWork work);

    // Starts an async call whose work runs on the block's work port and produces `result` bytes, which the
    // matching *Result API later copies out with xasyncGetResult(block, identity, ...).
    using XasyncHostWork = std::function<Hresult(std::vector<uint8_t>& result)>;
    Hresult xasyncBeginHostWork(XasyncBlock* block, const void* identity, const char* name, XasyncHostWork work);

    Hresult AME_WINABI taskQueueCreate(TaskQueueDispatchMode work_mode, TaskQueueDispatchMode completion_mode,
                                         void** queue);
    Hresult AME_WINABI taskQueueCreateComposite(void* work_port, void* completion_port, void** queue);
    Hresult AME_WINABI taskQueueGetPort(void* queue, TaskQueuePort port, void** port_handle);
    Hresult AME_WINABI taskQueueDuplicateHandle(void* queue, void** duplicated);
    bool AME_WINABI taskQueueDispatch(void* queue, TaskQueuePort port, uint32_t timeout_ms);
    void AME_WINABI taskQueueCloseHandle(void* queue);
    Hresult AME_WINABI taskQueueTerminate(void* queue, bool wait, void* context, TaskQueueTerminatedCallback cb);
    Hresult AME_WINABI taskQueueSubmitCallback(void* queue, TaskQueuePort port, void* context,
                                                  TaskQueueCallback callback);
    Hresult AME_WINABI taskQueueSubmitDelayedCallback(void* queue, TaskQueuePort port, uint32_t delay_ms,
                                                          void* context, TaskQueueCallback callback);
    Hresult AME_WINABI taskQueueRegisterMonitor(void* queue, void* context, TaskQueueMonitorCallback callback,
                                                   uint64_t* token);
    void AME_WINABI taskQueueUnregisterMonitor(void* queue, uint64_t token);
    bool AME_WINABI taskQueueGetCurrentProcessTaskQueue(void** queue);
    void AME_WINABI taskQueueSetCurrentProcessTaskQueue(void* queue);

    // The object QueryApiImpl hands out for the task-queue provider.
    HleObject* xasyncRuntimeObject() noexcept;
} // namespace ame::xbox
