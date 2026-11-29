# Changelog

This contains LLM generated summaries of changes made in recent revisions. Might be inaccurate.

## 11/28/2026-B

### D3D12 / bindless

- Replace the 256-element bindless window with a whole-heap bindless system. Each shader-visible CBV/SRV/UAV or sampler heap gets a compact `uint32` indirection SSBO in Set 0 that maps guest slots into a persistent, interned device-wide descriptor buffer pool. Slots stay sparse, so heaps larger than the old window (and larger than discrete-GPU per-set limits) work.
- Add the resource and sampler descriptor set layouts, typed-table metadata binding, and per-heap pool bookkeeping in `src/xbox/d3d12/bindless_heap.cpp`.
- Track dirty guest slots from `Create*View`, `CreateSampler`, `CopyDescriptors`, `CopyDescriptorsSimple` and direct guest writes. Propagate UAV handles and invalidate pool entries for forgotten VA ranges.
- Emit the indirection lookup in SPIR-V and clamp the pool index against the header's max index. Serialized shader bindings now carry the indirection and heap typed-table flags.
- Update the command executor to bind the persistent descriptor buffers, per-heap indirection SSBOs and typed table for each submission.
- Handle A8_UNORM targets by backing them with R8_UNORM and moving the alpha blend equation into the color slot so D3D12 alpha-slot blend factors keep their semantics.

### Vulkan / memory

- Add VRAM residency control: memory priorities (`VK_EXT_memory_priority` and `vkSetDeviceMemoryPriorityEXT`), memory budget queries, allocation requests with preferred/avoid flags, and host-memory overflow when device-local memory is preferred but exhausted.
- Give shadow images a residency role. Render targets and present images stay at the top priority. Sampled textures start medium, get demoted when cold, and spill to host memory under budget pressure.
- Route overlay, frame-dump and detile allocations through the priority-aware allocator.

### Presentation

- Add F10 screenshots. The presented image is read back and written to `AME_SCREENSHOT_DIR` (default `./ame-screenshots`) with a toast notification.
- Hide the cursor while fullscreen and focused, and restore it on focus loss or exit.
- Remove the `AME_PRESENT_DEBUG` test pattern and the blank-frame check it relied on. `present()` no longer takes frame/test-pattern arguments and always shows the source or black.

### Audio

- Move the XApu command layer out of `audio.cpp` into `src/xbox/xapu_opus.cpp` and add an asynchronous worker thread, a command queue (activate, deactivate, process, notify, reset), result-ready events and COM client tracking. Title audio threads no longer block on decoding.
- Add the XApu error HRESULTs for queue-full, pending results, invalid command/stream, already-active, buffer-too-small and bad Opus packet.
- Implement full XMA frame decoding in the SHAPE engine: frames that span packets and input buffers, hardware loop points (`numLoops`, loop start/end offsets, loop subframe end/skip), and the parser/buffer error statuses.
- Add XMA2 `decodeSingleFrame` for decoding an isolated frame without disturbing the packet carry buffer or skip state.
- Add ITU-R BS.775/BS.2051 stereo downmix for the static speaker bed, per-object volume in `[0, 1]`, end-of-stream ordering, and clipping handling in the MMDevice spatial client.
- Rework the ACP audio clock onto a condition variable and a joinable thread, and join it from the new `audioShutdown()` on HLE teardown.

### Runtime

- Seed `HKLM\...\Windows NT\CurrentVersion\OEM\ConsoleMode` with `0x64` for Series X and `0x60` for Series S so GDK's inline `XSystemGetDeviceType` reports the right model.
- When linking shader stages, rewrite only output `Location` decorations and leave input variable declarations untouched.

### Tests

- Add `d3d12_bindless` with a Win64 fixture covering SSBO, typed and texel buffers, UAV and sampled images, samplers, out-of-bounds null, `CopyDescriptorsSimple` and direct guest writes past slot 256. It runs on the default device, an AMD device and the validation layer.
- Add `vk_memory_residency` for budgets, priorities, pageable device-local memory and host overflow. There are default, AMD and validation variants.
- Add `mmdevapi` tests for the COM lifecycle, downmix, volume, end-of-stream, clock and clipping.
- Expand the XMA2, XApu Opus, shader, D3D12 graphics and dummy fixture tests.
- Ignore `/ame-screenshots`.
