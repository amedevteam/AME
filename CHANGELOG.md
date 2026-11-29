# Changelog

This contains LLM generated summaries of changes made in recent revisions. Might be inaccurate.

## 11/29/2026-B

### Memory waits / queues

- Resolve `Wait32BitValueX`/`Wait64BitValueX` in three tiers: pass when the guest word already compares, chain onto an already-submitted producer's Vulkan timeline semaphore, or park only that D3D12 queue's post-wait work on the CPU. Nothing blocked ever enters a shared `VkQueue`.
- Give each D3D12 queue a dedicated executor thread for parked continuations and each `VkQueueState` its own completion FIFO, and wake the waiter when a producer submits. Add an absolute hold timeout on top of the idle timeout.
- Track pending writes per address as a short queue with byte width and CPU/GPU origin. Same-queue waits honor stream order, and cross-queue waits pick the earliest passing producer submission under the wait mask.
- Make `ID3D12Fence::Signal` write the guest value unconditionally while keeping the internal timeline strictly increasing, with a non-monotonic fallback and waiter notification. `CommandQueue::Wait` parks when the signal is not submitted yet, and `Fence::Release` no longer blocks.
- Cover CPU-parked work in queue retirement with virtual-queue marks. Retired objects are destroyed when marks pass instead of calling `vkDeviceWaitIdle` in `Release`. Add `discardCommands`/`anyRecording`, and mark the device lost when a submit fails.

### Command lists

- Serialize recording with a per-list mutex and support execute-before-close: `KickoffX` and `Close` flush an open list's unreleased slice to its attached queue.
- Implement `D3D12XBOX_COMMAND_LIST_RESET_FLAG_MINIMAL_STATE`, persisting per-queue execution state across lists with intrusive ref-counted D3D12 objects.
- Add `ClearState`, `ClearUnorderedAccessViewUint`/`Float`, `ResourceBarrierX` action zeroing, root-parameter index bounds and a `DriverHintX` stub.
- Reference query heaps while recording so they survive CPU parking, and track which slots had `EndQuery` so only written slots are resolved.
- Treat zero-size vertex buffer views as null, validate indirect command signatures, account for a non-zero copy source box origin, and make placed-footprint and row-pitch checks format-aware.
- Implement compute root-parameter spill (`CommitParameterSpill`) through per-submission GPU-visible spill chunks, and stop reading GPU-written count buffers on the CPU.

### D3D12 resources / heaps

- Allocate D3D guest memory with console-matching XMem attributes (object/memory type, 2 MiB pages for large resource and shader-visible allocations, 64 KiB otherwise).
- Reserve a 256-byte-aligned sampler border-color table after each sampler heap and expose `GetSamplerBorderColorTableX`.
- Encode ray-tracing acceleration-structure SRVs, validate `GetResourceAllocationInfo` inputs and return `{0, 0}` on failure.
- Build image descriptions from an explicit `ResourceDesc`, and add known-texture/GPU-mapping queries, merged live-buffer sub-ranges and a memory generation counter.
- Defer destruction of shaders, query pools and semaphores instead of blocking in `Release`.

### Descriptors / bindless

- Support custom sampler border colors (`VK_EXT_custom_border_color`): per-heap border tables, an 8-word sampler cache key and border-color copying in `CopyDescriptors*`.
- Validate RDNA2 V#/T#/sampler invariants and guest mapping coverage before importing. Poisoned slots become null or stale instead of bogus imports, and recover when guest memory is remapped.
- Exclude live buffer sub-ranges (title scratch tails) from shader-visible heap scanning and write tracking, release slots inside newly excluded ranges, and bound heap sweeps by submission token and image-cache generation. Track UAV image slots separately.
- Enable compare sampling only for real compare functions, never with MIN/MAX reduction, and clamp sampler anisotropy/LOD bias.

### Virtual textures / images

- Add a mapping query: unmapped virtual textures are skipped and partially mapped (streamed) textures upload only resident mips, watching mapped sub-ranges.
- Add `prepareBatch` to coalesce layout transitions into one barrier, deduplicate images and run tiled uploads through one bounded reusable detile scratch buffer.
- Reload images when their pages are remapped even without a write watch, and make `forget` drop an image when the forgotten range starts inside it.
- Validate image creation against the physical device, drop usages the format cannot support, respect cube compatibility, fall back to `D32_SFLOAT_S8_UINT` when 16+8 depth/stencil variants are missing, and track the full guest footprint separately from the Vulkan allocation.

### Presentation / frame pacing

- Implement `CopyPageMappingsX`: validate ranges and page pools, remap physical pages through xmem, drop stale imports and join the queue FIFO so later work observes the new mapping.
- Validate `PresentX` arguments (flags, view count, plane resources and rects), capture planes before parking, present in queue order, and return device-removed while suspended.
- Fix frame-event scheduling: interval changes clear the ORIGIN scheduled bit, `ScheduleFrameEventX` validates offsets, and a concurrent interval change aborts a stale wait.
- Mark the swapchain stale when relay creation or a presenter submit fails.

### Cache / runtime

- Add a minimum code size to the translation cache: small RDNA2 programs bypass disk reads and writes and translate directly.
- Add `xmemRangeMappingState`/`xmemRangeMapped` and `xmemGraphicsAddressEnd`, and report range mapping coverage to the image cache and bindless system.

### Tests

- Extend the bindless fixture with poisoned heap slots (bogus V#/T#, MSAA/mip overflow, invalid swizzles, bad sampler ranges) and add co-tenant memory-wait, CPU-gate, wait-before-signal, fence-release and mid-list fallback scenarios.
- Add translation-cache small-program bypass coverage and virtual-texture partial-mip, `prepareBatch`, `mappingChanged` and overlap-`forget` tests.
- Trim the overlay test to compile counters and show/hide timing.

## 11/29/2026-A

### Presentation

- Composite the second `PresentX` plane as a premultiplied-alpha UI overlay in the color-conversion pass, in the destination's linear space, matching the GDK plane order (SDR+SDR, HDR background on plane 1, or HDR on plane 0 with an SDR GameDVR mirror on plane 1).
- Scale a differently sized overlay bilinearly (`src_width`/`src_height` in the push constants) and keep per-plane descriptor sets so background and overlay are converted separately.
- Composite the overlay into F10 screenshots and frame dumps, including the SDR tone-mapped copies.
- Drop the frame number from the debug HUD.

### D3D12

- Add `CreateCommittedResourceX`, `CreateCommittedResource1` and `CreateCommittedResource2` entry points for D3D12X/FidelityFX resource creation, plus a `SetShaderScratchSpaceX` stub.

### Tests

- Add CPU and GPU dual-plane compositing cases to the present-color test and update the HUD text expectations.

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
