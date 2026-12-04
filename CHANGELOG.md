# Changelog

This contains LLM generated summaries of changes made in recent revisions. Might be inaccurate.

## 12/04/2026-A

### Rendering status

- The game now renders the game world with only minor graphical defects; this revision is mostly game-breaking bugfixes, native ray tracing and frame-time/residency work.

### Native ray tracing

- Native ray tracing is enabled by default (`AME_RT_NATIVE=0` falls back to the emulated walk). TIR finds `XboxRayQuery` traversals and lifts HT/ShortStack/GatherVBuffer-with-far walks to `SPV_KHR_ray_query`, keeping native any-hit code and ray flags; programs that do not lift keep the emulated walk.
- HLE `XboxBvhBuilder.dll` now builds Vulkan BLAS/TLAS keyed by guest VA, writes the shadow tables lifted traversals read, handles prebuild sizes, rehydrated and COMPACT structures, and fills `is_as_table`; `AME_BVH_LOG` reports builder calls.
- Native BLAS builds decode the title's packed meshlet index stream (format 53) and quantized positions (format 16, including stride/winding), ignore indices past `VertexCount`, and keep oversized rehydrated shadow tables inside the title's blob or move them to a guest arena.
- Build cost fell with pooled device-local scratch, shared COMPACT structures and 16-byte shadow stores. The differential RT harness covers all 64 recipes, with builder tests on both vendors.

### Game and API fixes

- ExecuteIndirect runs as generated commands with console command signatures, including DispatchMesh; nested occlusion queries use query segments (restoring culled static world geometry), and SetPredication uses conditional rendering.
- XAsync completion/status/registry now match the GDK, fixing autosave deadlocks and callbacks reusing freed blocks; DStorage runs a queue's batches in order; GameInput tracks each device callback; the thread reaper joins only returned host threads; XStore serves the full game offline.
- CPU-staged uploads report guest writes as of their submission, fixing Bink's chroma stripes; implicit-LOD sample results reach helper lanes, fixing the intro on NVIDIA; present skips frames instead of reusing objects still in flight.

### Visual correctness

- Depth/stencil planes: UAV stores and bindless SRVs go through colour/stencil plane images, stencil SRVs read the stencil aspect, copies and comparison samples follow the correct plane, and D16/D16S8 planes work. This restores material IDs and deferred lighting.
- Image classes: infer integer classes per program and build 8/16-bit/RGB10A2_UINT variants, fixing lost material flags; 64-bit image atomics use R64ui views, and storage buffers bind below their base with offset entries when alignment demands it.
- Descriptor/buffer fixes: T#/V# words used as data load the real guest words, untyped MUBUF bounds checks follow the ISA, partial texture arrays load mapped levels slice by slice, and CopyResource copies texture shadow images.
- Shader fixes: `v_cndmask` source modifiers, out-of-range LDS reads, `v_bfe`/`v_perm`/`s_lshl_add`, MODE.IEEE min/max, RDNA2 NaN/legacy multiply/FMA rules, wave64 split memory/LDS/shuffle caching, and whole-mask vccz/execz.
- Integer clear colours saturate and truncate like the console instead of casting undefined floats; DSV depth clears clamp to [0, 1].

### Performance and memory

- Image-cache lock audit: descriptor tables write unlocked and take the lock per image lookup, draws/dispatches release it once their targets/uploads are begun, upload waves and RGB9E5 cuts submit unlocked, and image creation/views/frees and memory-priority changes leave the lock.
- VRAM residency: use other buckets' VRAM before host memory, drain mostly-free host blocks with their own retired-ring quota, zero unwritten parts of a first upload, keep bindless-held images' priority, evict idle sampled images, and refuse upload staging past twice its cap.
- Images up to 16 MiB share 64 MiB blocks allocated off-lock; the bindless pool is sized from device limits and a 64 MiB budget (~1.03M slots on NVIDIA Ada, ~418K on an RDNA2 iGPU); slot moves/retirement wait only for submitted work and in-flight indirection is frozen on NVIDIA.
- Write tracking harvests skip the page-table walk when no page faulted, split long spans into 32 MiB pieces across the scan pool, serve every translation that started before them, and use versioned reports so GPU-written images skip scans. A 4 GiB harvest fell from 14-29 ms to 1.6-1.9 ms and simulated frame waits from 98-113 ms to 17-21 ms.
- Compile holds default to loading/menu frames with guest time paused; spilled dispatches no longer re-write their table and drain the queue; address-table entries cache per invocation; `s_nop`/`s_waitcnt` no longer emit device barriers.

### Diagnostics and tests

- Add pixel tracing, raw pass dumps, per-draw texture/buffer dumps, memory-call logging, descriptor/image-alias audits, BVH logging, NVTX ranges and loss/fault reports naming guest images.
- Tests cover native RT builds on both vendors, ray-query and diff-rt recipes, wave64 oracles, depth planes, partial arrays, integer images/atomics, SSBO offsets, clear/copy, image eviction/references and thread-safety stress, plus harvest/upload benchmarks.

## 12/01/2026-A

### Shaders: TIR and per-thread execution

- Add TIR, a typed per-thread IR behind `AME_SHADER_IR` for VS/PS and `AME_SHADER_IR_CS` for compute. It builds SSA from the lifted program (registers, EXEC, VCC and SCC only exist during construction), keeps semantic value types, and runs simplify, branch facts/folding, value numbering and DCE before the SPIR-V backend structurizes the folded CFG. The emitter's module infrastructure moved into `SpirvModule` with byte-identical output.
- TIR lowers guest-address vector loads/stores, typed and runtime-format buffers, atomics/coherent accesses, 64-bit compares and shifts, SGPR spills and code-table loads, with mask/bitcast folding through selects and merges. The first coverage pass cut the PS corpus from 343.0M to 307.1M words; mask/bitcast folding alone later cut TIR PS modules 148.9M to 102.6M, and the RTShadowTrace32 family fell from 8.99M to 5.77M.
- Vertex and pixel shaders now use the per-thread form: all 12,101 PS and 2,236 VS qualify, `s_wqm` enables helper fragments, and quad-neighbour reads (`ds_swizzle`, DPP quad permutations) are rebuilt from the fragment's own value plus `OpDPdxFine`/`OpDPdyFine` instead of subgroup shuffles. Only mesh shaders still use subgroup operations.
- Compute runs per thread only where lanes provably cannot interact; wave operations otherwise use the wave-emulated form. Wave32 programs with interacting lanes can use an opt-in invocation mode (`AME_SHADER_SIMT=1`, with ballots, reductions, readlane, DPP and swizzles as subgroup operations); `=full` adds shuffles and wave-synchronous LDS. It stays opt-in because of a lit-pass colour miscompile.
- Add `AME_SHADER_IR_QUAD` per-quad control flow for pixel shaders as an opt-in experiment, and a loop budget (`AME_SHADER_LOOP_BUDGET`, default 1M turns) so a non-terminating shader leaves its loop instead of hanging the GPU.

### Shader correctness and compile time

- Bounds-check LDS accesses like the hardware: out-of-range reads return 0 and writes are dropped into spare dwords, preventing the `CS_SortRayTiles` histogram from faulting the device.
- Keep wave-synchronous LDS code (a read after a write with no `s_barrier`) in dual-banked half waves, add a subgroup barrier after its LDS writes, and keep scalar-destination VALU out of lane-varying analysis; prefix scans no longer count as reductions.
- Shape guest address arithmetic for NIR (`OpBitFieldUExtract` for dword indices, `a - (a & 3)` for alignment), unguard non-array texel-buffer loads, and outline runtime-format typed loads. OneOver2RPP compiles in 29.7 s instead of 77.8 s and `CS_ScreenProbes_ActivateProbes` shrinks from 1.31M to 513K words.
- Fix the TIR code-table base being read after `sdata` writes, forward SGPR spills through pure spill VGPR lanes, and add fallbacks for float atomic min/max and gather4 LOD (`AME_SHADER_GATHER_LOD=0`, `AME_SHADER_FLOAT_ATOMICS=0` reproduce the old NVIDIA form).

### D3D12 runtime

- Substitute RGB9E5 images with B10G11R11 only when the title writes them as storage or targets, and convert at the boundaries (uploads, copies, readbacks, blit fallback) with `rgb9e5_convert.comp`. Other RGB9E5 uses stay native; `AME_FORCE_RGB9E5_SUBSTITUTE=1` forces the substitute.
- Key graphics shader objects by program and cache only the driver compile by final SPIR-V, fixing variants that shared a root layout and read the wrong descriptors. Decide robust-buffer-access support before naming the cache directory and keep `robustBufferAccess` on (`AME_VK_ROBUST_BUFFERS=0` disables) so out-of-buffer guest reads cannot fault the GPU.
- Compile shader objects on a runtime pool, wait at first use, size the pool by admission and a 3/4 memory limit, and admit compiles of 4K+ words; the NVIDIA estimate is 2.5 KiB per SPIR-V word. When the title binds a pipeline, its still-queued shaders move to the front; urgent compiles jump the gate, and the title is held at present during a PSO backlog while idle presents keep the overlay visible.
- Raise the NVIDIA word cap to 600K, serialise the `XboxBvhBuilder` kernels with a compute barrier (`AME_BVH_SERIALIZE=0` off), and add `AME_SERIALIZE_DISPATCHES=1` for title dispatches recorded without barriers.
- Reap retired imports from the front, stopping at the first batch the GPU still uses, and add `AME_RETIRE_OVERWRITTEN=0`, `AME_SKIP_PROGRAMS`, `AME_WHITE_PROGRAMS` and `AME_DEBUG_NO_RETIRE` diagnostics.

### Memory, imports and write tracking

- Import XMem backing once per slab instead of per guest range: long-lived slab imports (`AME_VK_SLAB_MIB`, default 64) become windows for contiguous ranges, sparse views where the driver allows (RADV `vkQueueBindSparse` per remap batch), or page lists keyed by physical page sequence; NVIDIA uses windows/page lists. Freed pinned pages are zeroed instead of hole-punched.
- Scale `WriteTracker` to tens of thousands of watches with a per-size-class spatial hash and interval-set trees, release the lock during `harvest()`/`rearmBatch()`, and re-arm all watches of a batch in one coalesced scan.
- Mark only the exact bytes the loader wrote, recover a harvest span that lost tracking by halving it with read-only scans down to 64 KiB, and stop null pages from aliasing every other null mapping.
- Harvest guest writes once per started submission rather than on every bindless sync, drop producer-page ownership per remapped range, and retire overwritten images at the frame boundary only if still stale. Log why images re-uploaded and the tracker's size every 10 s.

### Xbox runtime and presentation

- Serve XPersistentLocalStorage from `<save-dir>/PersistentLocalStorage/<title id>` mounted as `S:\` with the `MicrosoftGame.config` `SizeMB`, answering `GetPathSize`, `GetPath`, `GetSpaceInfo` and the space prompt; log XGameSave operations.
- Implement `GetFrameStatisticsX` with QPC times of the last 17 presented frames (present queue, origin and display interval), which the title uses for its frame-timing table.
- Add launcher `AME_PEEK=[+]<va>[:bytes],...` to sample guest globals once a second until they change.

### Debugging and profiling

- `AME_GPU_PROFILE` times each translated command with GPU timestamps, reports GPU time per program and queue, idle gaps and CPU waits, and splits translation into image-cache lock waits, bindless heap sync and uploads.
- Add `AME_TRACE_PROGRAMS`, `AME_TRACE_DUMP` (per-dispatch images/buffers), `AME_TRACE_DRAW_PS`, `AME_TRACE_ROOT_TABLES` and `AME_SHADER_EXPLAIN_BLOCKERS`; extend present dumps with `snap`/F9, `AME_SNAP_PEEK`, per-draw drawlog state/root tables/constant buffers, and text-only drawlogs.
- Map Aftermath shader hashes to guest programs and keep their SPIR-V with `AME_AFTERMATH_SAVE`; the fault report names the descriptor or address-table entry behind a bad access.
- Improve `ame-dev` diffing: `diff-shaders` dual-bank/partial limits/no-contraction and `diff-graphics` shards, draws, vertex output stages and noise-floor candidates; dev tools translate with the runtime's target features.

### Tests

- Add RGB9E5 substitute, D3D12 frame statistics, BVH check, float atomics and gather4 LOD tests, plus page-mapping remap coverage and the `pe_exec` autosave/XGameSave sequence.
- Extend write-tracker tests and add 40,000-watch and Vulkan import benchmarks; grow the shader tests with TIR and per-thread lowering, wave64 LDS lockstep, and RDNA2 oracle cases.

## 11/29/2026-E

### Platform / memory imports

- Prefer udmabuf physical-range imports over amdgpu userptr on RADV, and avoid userptr when sparse udmabuf chunking can cover the range. This removes the Linux 6.x HMM `hmm_range_fault`/`UFFDIO_WRITEPROTECT` ping-pong that produced multi-second UMA frame stalls.
- Add `WriteTracker::watchesOverlapping`/`excludeBridgedRange` and the `setHostImportHook` path so a genuine userptr import detaches overlapping uffd watches (including page-pool aliases) and excludes the range from bridged spans. Bindless descriptor heaps do the same through `onHostPointerImported`.
- Retire GPU imports before returning freed physical pages to the free list, notify mapping changes before `UFFDIO_REGISTER`, populate import pages on host-pointer fallbacks, and drain cross-queue waits in `CopyPageMappingsX`. Add `xmemAllocDefault`/`xmemFreeDefault` for host executor threads.
- Scale UMA image slabs on integrated GPUs (8/32/64 MiB, slabbed images up to 16 MiB, versus 4/8/16 MiB and 4 MiB on dGPU) to cut BO counts and kernel compaction stalls, and prefer low-4 GiB allocations for compute spill chunks.

### Uploads / write tracking

- Unify CPU upload waves so linear copies and detile tasks share one staging wave and command buffer instead of forcing a split, and reuse pooled CPU staging buffers sized to the batch scratch target across waves.
- Size the CPU staging pool by host RAM (512/1024 MiB above 32 GiB, otherwise 256/512 MiB) and add a soft ~20 ms `prepareBatch` wait budget plus a hard 100 ms wait only past 2x the in-flight cap.
- Add `WriteTracker::watchBatch` to register many watches under one lock and coalesce adjacent uffd arm ioctls across the batch, with deferred per-image registration and per-item fallback when a range cannot be armed.

### Shaders

- Handle compute parameter spill tables: track inline versus spilled user-data dwords (16 for CS, 32 for graphics), seed `s[user_sgpr_base+0..1]` as the spill pointer, resolve spilled root descriptors to root SSBOs while lowering spill-table `s_load` through `translate_guest_address`, and taint inline user data used by raw addresses so it loads from `PushConstants`.
- Lower untyped runtime-V# MUBUF load/store/subdword/atomic through `translate_guest_address` and `PhysicalStorageBuffer64` (48-bit base, stride, `num_records`, `OOB_SELECT` decoded from the V# SGPRs) instead of dead zero bindings. This removes the `XboxBvhBuilder.dll` compute hang.
- Route 32-bit wave64 scalar writes through `writeSgprU32` so `exec_lo`/`exec_hi`/`vcc_lo`/`vcc_hi` merge cleanly, lift `s_waitcnt_vscnt` null/0 to device memory barriers, emit `Coherent` with acquire/release for glc/device atomics, mask initial compute EXEC against DispatchX thread limits, and fix raw MUBUF/SMEM alignment and offset edges.
- Flatten deep CFG cascades: strip dead far-jump trampolines, thread empty jump blocks into their predecessors, drop unreachable blocks, and re-run the structurizer with flat RPO sibling sequences when cascades or depth exceed the thresholds, avoiding deep `OpSwitch` nesting and O(k^2) ladders. Emit a plain `OpSelectionMerge` for hoisted ifs and cut `s_mask_` maintenance down to EXEC/VCC-mask SGPRs with profitability filtering.
- Run lane-independent compute programs one thread per invocation: `laneBlockers()` finds programs whose lanes cannot observe each other or the wave (no shuffles, quads or mask arithmetic; uniform EXEC masks, uniform `readfirstlane` and run-while-any-lane-live loops are recognized) and emits them as a wave of one lane with per-thread branches and no subgroup operations. 712 of 2,689 compute programs qualify, their SPIR-V shrinks 41%, and `CS_ScreenProbes_ActivateProbes` drops from 3.29M to 1.31M words. `AME_SHADER_PER_THREAD=0` disables it.

### D3D12 runtime

- Honor DispatchX `USE_THREAD_DIMENSIONS` by converting thread counts into ceiling workgroup counts and carrying the thread limits in 20-dword compute push constants (dwords 16..18).
- Allocate and free compute spill chunks through the XMem defaults with zeroing on recycle, add transfer/host barriers to `Translation::writeValue`, and record per-piece and open-query metadata in submission crumbs.
- Deduplicate shader builds with single-flight caches keyed by bytecode, canonical program hash and SPIR-V hash, so concurrent PSO workers share one translation and one `vkCreateShadersEXT` result. Share the device-wide bindless descriptor set layouts and bind sets 3/4 only when used.
- Hash the extracted program canonically for the on-disk `.xlat` key so identical shaders in different DXBC containers share one entry. Lower the translation-cache minimum to 1024 bytes, cache RADV shader objects with at least 4 KiB SPIR-V (RADV has no internal shader-object disk cache), and report unique translations/shaders plus xlat and binary hit rates in the HUD.

### NT

- Serialize unhandled-exception crash logs with a mutex and log the faulting TID, VM mapping description, GPRs, and safe 64-byte register memory dumps via `vmRead`; use `vmRead` when scanning stack slots.

### Tests

- Cover the canonical `hashProgram` digest (and that every translation-relevant field changes it) in the translation-cache tests.
- Add `watchBatch` coverage for adjacent and multi-range items, write and `markWritten` detection, unwatch, span coalescing and per-item fallback in one coalesced span.
- Extend the shader tests with compute spill/raw MUBUF, wave64 half-mask/glc/vscnt/thread-limit cases, flat-in-loop CFG depth and pending clears, plus RDNA2 oracle regressions.

## 11/29/2026-D

### Write tracking / userfaultfd

- Pre-register every mapped VMA with uffd WP at XMem allocation and map time (`WriteTracker::registerRegion`) without write-protecting pages, so later `arm`/`watch` takes the `UFFDIO_WRITEPROTECT` fast path under the shared mmap read lock with no VMA splits. Unregister on free and unmap, including consecutive unmap runs, outside the XMem mutex.
- Bridge small gaps (up to 4 MiB, capped at 64 MiB per span) between watches inside a registered region, index watches in 1 MiB buckets with ranges over 16 MiB kept in a separate list, and detach dead or unrearmable ranges so they stop poisoning coalesced harvest spans.
- Promote an unwatched dirty gap seen twice to hot and drop its WP so actively written CPU buffers stop faulting. Add `HarvestStats` (spans, fallbacks, dead ranges, dirty runs) and `isWatchIntact`.

### D3D12 imports / images / bindless

- Coalesce partially overlapping `vk_imports` into a bounded union import and retire subsumed imports behind queue marks, reclaiming completed retirements before new backing allocations.
- Suballocate optimal images up to 4 MiB from priority-aware 4/8 MiB slabs, segregate textures at or below 64 KiB into their own slab bucket, and free a slab when its last image goes away.
- Index bindless resource slots by guest VA (bucketed multimap plus a separate large-span set) for O(log N + hits) invalidation, keep stale slots refreshable instead of permanently poisoning them, and track retired import ranges in a ring for incremental revalidation.
- Restrict zero-copy `VK_EXT_image_drm_format_modifier` images to dma-buf backing (never render targets or GPU-written images), and handle depth/colour aliases at one VA, image range retirement and view usages correctly.

### CB/DB aliasing and lifetime

- Prefer the RTV/DSV's snapshotted `ResourceDesc` over `dev.textures[va]` for placed transient targets that alias one VA with different formats, dimensions, layers or MSAA counts; force the PSO sample count to agree with the bound attachments and fix 3D clears to use base array layer 0 with one layer.
- Replace images that are too small, incompatible as colour/depth aliases or missing the requested usage, coalesce `mappingChanged` notifications, and unwatch pages before a remap so they cannot poison later harvests.
- Defer guest `XMemFree` of retired command-allocator blocks until queue marks pass, preventing userptr PTE invalidation while GPU work still references the memory.
- Skip arming `uffd_wp` on RADV amdgpu userptr ranges (such as default shader-visible heaps), where `PAGEMAP_SCAN` would synchronously wait on in-flight GPU work, and use the shadow memcmp check instead.

### CPU detiling

- Add a multi-threaded CPU block-slab detiler (`cpu_detile.cpp`, `CpuDetilePool`) bit-exact with `detile.comp` for 256 B/4 KiB/64 KiB swizzles and 1/2/4/8/16 bytes per element, with XOR LUTs, AVX2 zero-scan/copy fast paths and dynamic chunking. Small batches run inline.
- Wire it into `VkImageCache::prepareBatch` behind `AME_CPU_DETILE` (on by default, `0`/`off` disables). On the CPU path both tiled and linear subresources are copied from host RAM into pooled staging buffers (128 MiB free pool, 256 MiB in-flight backpressure) and uploaded in waves, avoiding per-copy `vk.resolve()` BO imports. The path is used only when no copies were already written.

### Shaders

- Give pure SGPR-spill VGPRs (only constant-lane `v_writelane_b32`/`v_readlane_b32`) per-`(vgpr, lane)` Function variables, and mixed VGPRs `{val, valid}` lane shadows invalidated by regular writes, so waves demoted to 32 lanes, partial waves and broadcasts cannot corrupt spills.
- Clamp dynamic `OpGroupNonUniformBroadcast` lanes to 32 when a wave64 shader runs on 32-wide subgroups, and include the translated stages in the shader cache key.
- Gate the `subgroup64` feature per graphics stage using the device's subgroup-size stage mask.

### Runtime

- Convert `nt::MemorySpace` to a `shared_mutex`, add bounded `queryCommittedDataSpan`, and use it for `xmemRangeMappingState`/`xmemMappedSpan` so large reservations no longer trigger full VAD scans.

### Overlay / docs

- Show `AME (ver. ...)` and `Master GPU` in the debug HUD.
- Add `docs/hybrid-gpu.md`, a design proposal for a Master dGPU plus optional UMA Slave iGPU offload (`udmabuf`/`SYNC_FD` transport, workload matrix, benchmark gates), and link it from the architecture and handoff docs.

### Tests

- Add `cpu_detile` parity coverage across swizzle modes and element sizes.
- Extend the write tracker (pre-registered VMAs, bridged spans, dead-watch detach, bucket index), `test_shader` (lane spills, subgroup64 gating) and `test_vk_address_table`/`test_vk_memory_residency` (import coalescing, slab packing and reuse).
- Extend the XG detile tests with split `prepareBatch` on both the GPU and CPU paths and target aliasing (depth/colour replacement, usage checks, retired image ranges).

## 11/29/2026-C

### GPU synchronization / memory waits

- Replace the per-address pending-write queue with a virtual-queue write ledger. Each producer entry moves through `snapshotted` -> `translated` -> `submitted` and records its owning VQ, timeline and point, so a wait can pass, chain onto a producer's own timeline semaphore, or park.
- Honor stream order for same-VQ waits, pick the newest non-superseded submitted producer on another VQ under the wait mask, and mark VAs used by non-monotonic comparisons (`<`, `==`, `<=`, `!=`) so producer segments cut right after the write.
- Resolve cross-queue waits on a shared `VkQueue` on the CPU through a completion monitor (`VK_SEMAPHORE_WAIT_ANY_BIT`) before submitting, so a parked queue cannot head-of-line block co-tenant queues.
- Make `ID3D12Fence::Signal` write the fence word unconditionally. `CommandQueue::Signal` writes the mirror through the queue's own virtual-queue timeline and promotes its ledger entry, and a null-event `Wait` blocks on the guest word through the ledger instead of a dedicated timeline semaphore.
- Add a wait-for-graph watchdog that dumps every parked D3D12 VQ, its word and its ledger on a stall. `AME_GPU_WAIT_TIMEOUT_MS` now only releases the wait when explicitly set; otherwise stalls are reported, not released.
- Count tenants per `VkQueueState` for shared-queue decisions, wake on `WAIT_ANY` completions (`pendingQueueNextValues`/`reapCompletedQueues`), and let fence waiters sleep on the completion monitor instead of polling.

### Shaders

- Parse FSPX entry kind 7 (`0x40` block with 32-byte `0x41` records) into `used_resources` and `root_layout` so FidelityFX/ACCC shaders bind their real resources instead of the oracle ABI.
- Read `COMPUTE_PGM_RSRC2.LDS_SIZE` from FSPX kind 0 so programs declaring more than 4 KiB LDS get their allocation.
- Follow coalesced `s_load_dwordx16` descriptor-table fetches, fold `s_bfm_b32`/`s_mov_b64` inline static sampler constants, and resolve indexed `s_buffer_load` bindings.
- Bound root SRVs/UAVs by the live buffer, import or XMem tail up to `maxStorageBufferRange` instead of 64 KiB (CBVs stay at 64 KiB), and zero `prim_indices` for every output primitive slot while setting `cull_prim` across lane groups.

### Images / bindless

- Import UMA guest textures zero-copy with `VK_EXT_image_drm_format_modifier` (`LINEAR`, `64KB_S`, `64KB_D`) over udmabuf on RADV, with remap-safe retirement.
- Split large `prepareBatch` upload waves across `cut()` submissions and reuse one staging buffer (512 tasks / 32 MiB on iGPU, 1024 / 64 MiB on dGPU), flushing pending uploads before descriptor allocation.
- Harvest guest writes once per submission and make `syncResourceHeap()` O(dirty) incremental.
- Fix the GPUVM UAF in `reapRetiredLocked()` by honoring virtual-queue completion marks, fix the backwards `failed_` witness cache in `resolve()`, skip zero-address stale slot refresh and partial 64 KiB probes, drain device-lost paths, and record dispatch grid sizes in GPU markers.

### Platform / write tracking

- Add `WriteTracker::harvest`, `takePending`, `markWritten` and `coalescedSpanCount` to scan coalesced `PAGEMAP_SCAN` spans instead of one ioctl per watch, with `rearm_on_fail=false` so a remapped sub-range falls back to per-watch scans without clearing sibling dirty bits.
- Drop scattered 64 KiB `hostPageLocked` views from `xmemPageAliases()` and mark mapped page views dirty directly in `xmemCopyPhysical()`.

### Command execution

- Split `command_execute.cpp` into `command_descriptors.cpp`, `command_graphics.cpp`, `command_queue_exec.cpp` and `submission_crumbs.cpp` behind a shared `command_execute_internal.hpp`.

### FidelityFX

- Add an opt-in HLE for `amd_fidelityfx_loader_xbox.dll` (FidelityFX API v2). `AME_UPSCALER=native` (the default) registers nothing; `noop` and `passthrough` implement `ffxConfigure`, `ffxCreateContext`, `ffxDestroyContext`, `ffxQuery` and `ffxDispatch` for the upscale and reactive-mask descriptors.
- Scale the color resource in `passthrough` with `vkCmdBlitImage` when the queue and formats allow it, falling back to a bilinear compute pass (`texture_blit.comp`), recorded into the title's command list via a new `blit_texture` command and blit state in the executor.
- Shadow package DLLs with the synthesized HLE image so a title load from the package still reaches the stub.

### Tests

- Add `d3d12_mesh` (DispatchMesh, indirect DispatchMesh fed by bindless `s_buffer_load`, root SRV larger than 64 KiB, PerVertexKHR PS, depth-only MS) and `fidelityfx` (context/query/dispatch, quality-mode math, noop and passthrough blit), each with AMD and validation variants.
- Extend the write tracker, D3D12 memory-wait, XG detile, Vulkan address-table and shader tests with coalesced harvest, zero-copy dma-buf import, split upload waves, failed-import witnesses, VQ retirement and FSPX coverage.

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
