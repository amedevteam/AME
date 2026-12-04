// Device-loss submission crumbs and GPU marker reporting.

#include "platform/host_vm.hpp"
#include "xbox/d3d12/command_execute_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <string>

namespace ame::xbox::d3d12
{
    namespace
    {
        // The programs of each queue's recent submissions: after a device loss, the first submission a queue did not
        // complete names the programs that may have faulted. Programs stay alive while their lists are unretired.
        struct SubmissionCrumb
        {
            uint64_t first_value{0}; // the list's first submission
            uint64_t value{0};       // its last submission so far
            uint32_t tag{0}; // the low 16 bits of its first submission's value (its GPU markers carry it)
            std::vector<const shader::NativeProgram*> programs{};
            std::vector<GpuMark> marks{};
        };

        struct SubmissionCrumbs
        {
            std::mutex mutex;
            std::map<VkQueueState*, std::deque<SubmissionCrumb>> queues;
        };

        SubmissionCrumbs& crumbs()
        {
            static SubmissionCrumbs c;
            return c;
        }

        std::string programHashes(const std::vector<const shader::NativeProgram*>& programs, size_t first, size_t end)
        {
            std::string list;
            for (size_t i = first; i < end && i < programs.size(); ++i)
            {
                char hex[24];
                std::snprintf(hex, sizeof(hex), " %016llx",
                              static_cast<unsigned long long>(shader::programCodeHash(programs[i]->code)));
                list += hex;
            }
            return list;
        }
    } // namespace

    void publishCrumb(VkQueueState& q, uint32_t tag, uint64_t value,
                      const std::vector<const shader::NativeProgram*>& programs, size_t programs_from,
                      const std::vector<GpuMark>& marks, size_t marks_from, bool first)
    {
        auto& c = crumbs();
        std::lock_guard lock(c.mutex);
        auto& subs = c.queues[&q];
        if (first || subs.empty() || subs.back().tag != tag)
        {
            subs.push_back({value, 0, tag, {}, {}});
            // Keep the last 16 lists, and every list the queue may not have finished: the oldest unfinished one is
            // where a lost queue stopped, and a frame can queue more than 16 lists behind it.
            const uint64_t done = q.completed_seen.load(std::memory_order_relaxed);
            while (subs.size() > 256 || (subs.size() > 16 && subs.front().value <= done))
            {
                subs.pop_front();
            }
        }
        SubmissionCrumb& sub = subs.back();
        sub.value = value;
        sub.programs.insert(sub.programs.end(), programs.begin() + static_cast<ptrdiff_t>(programs_from),
                            programs.end());
        sub.marks.insert(sub.marks.end(), marks.begin() + static_cast<ptrdiff_t>(marks_from), marks.end());
    }

    void reportLostSubmissions(VkBackend& vk)
    {
        auto& c = crumbs();
        std::lock_guard lock(c.mutex);
        auto show_commands = [&](const SubmissionCrumb& sub, size_t from) {
            for (size_t i = from; i < sub.marks.size() && i < from + 3; ++i)
            {
                // Consecutive uses of one program are recorded once, so a command that added none ran the last
                // program recorded before it.
                const size_t end = sub.marks[i].programs_end;
                const size_t first = std::min<size_t>(i == 0 ? 0 : sub.marks[i - 1].programs_end, end > 0 ? end - 1 : 0);
                const GpuMark& m = sub.marks[i];
                size_t piece_lo = i;
                while (piece_lo > 0 && sub.marks[piece_lo - 1].piece_index == m.piece_index)
                {
                    --piece_lo;
                }
                size_t piece_hi = i;
                while (piece_hi + 1 < sub.marks.size() && sub.marks[piece_hi + 1].piece_index == m.piece_index)
                {
                    ++piece_hi;
                }
                AME_LOG_ERROR("d3d12_xs",
                              "    command %zu (piece %u, cmds %zu..%zu, open_queries %u): op %u (counts %u %u %u), "
                              "programs:%s",
                              i + 1, m.piece_index, piece_lo + 1, piece_hi + 1, m.open_queries,
                              static_cast<unsigned>(m.op), m.args[0], m.args[1], m.args[2],
                              programHashes(sub.programs, first, end).c_str());
                if (m.bvh_roots[0] != 0 || m.bvh_roots[1] != 0)
                {
                    AME_LOG_ERROR("d3d12_xs", "      BVH builder roots: 0x%llX 0x%llX 0x%llX 0x%llX",
                                  static_cast<unsigned long long>(m.bvh_roots[0]),
                                  static_cast<unsigned long long>(m.bvh_roots[1]),
                                  static_cast<unsigned long long>(m.bvh_roots[2]),
                                  static_cast<unsigned long long>(m.bvh_roots[3]));
                }
                if (m.indirect_snapshot != 0)
                {
                    if (const auto w = vk.indirectSnapshot(m.indirect_snapshot))
                    {
                        AME_LOG_ERROR("d3d12_xs", "      first argument record as the GPU read it: %08X %08X %08X %08X",
                                      (*w)[0], (*w)[1], (*w)[2], (*w)[3]);
                    }
                    else
                    {
                        AME_LOG_ERROR("d3d12_xs", "      first argument record not read: the GPU did not reach it");
                    }
                }
                if (m.indirect_args != 0)
                {
                    // The arguments as the CPU sees them now (guest memory is host memory).
                    uint32_t count = m.args[0];
                    const bool counted = m.indirect_count != 0 && platform::vmRead(m.indirect_count, &count, 4);
                    std::string words;
                    for (uint32_t k = 0; k < std::min(count, m.args[0]) && k < 4; ++k)
                    {
                        std::array<uint32_t, 5> w{};
                        if (!platform::vmRead(m.indirect_args + uint64_t{k} * m.indirect_stride, w.data(),
                                              std::min<size_t>(sizeof(w), m.indirect_stride)))
                        {
                            words += " (unreadable)";
                            break;
                        }
                        char part[80];
                        std::snprintf(part, sizeof(part), " [%08X %08X %08X %08X %08X]", w[0], w[1], w[2], w[3], w[4]);
                        words += part;
                    }
                    AME_LOG_ERROR("d3d12_xs", "      ExecuteIndirect: args 0x%llX stride %u, count %s%u (max %u):%s",
                                  static_cast<unsigned long long>(m.indirect_args), m.indirect_stride,
                                  m.indirect_count == 0 ? "(none) " : counted ? "" : "(unreadable) ", count, m.args[0],
                                  words.c_str());
                }
            }
        };
        for (auto& [queue, subs] : c.queues)
        {
            uint64_t done = 0;
            if (vkGetSemaphoreCounterValue(vk.device(), queue->progress, &done) != VK_SUCCESS || done == 0)
            {
                done = queue->completed_seen.load(std::memory_order_relaxed);
            }
            for (const auto& sub : subs)
            {
                if (sub.value <= done)
                {
                    continue;
                }
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: submissions %llu..%llu not complete (done %llu), %zu programs:%s",
                              queue->family, queue->index, static_cast<unsigned long long>(sub.first_value),
                              static_cast<unsigned long long>(sub.value), static_cast<unsigned long long>(done),
                              sub.programs.size(), programHashes(sub.programs, 0, sub.programs.size()).c_str());
            }
            if (!vk.gpuMarkers() || subs.empty())
            {
                continue;
            }
            // The kernel may signal a lost context's fences, so the progress value can claim work the GPU never
            // ran; the marker, written after each command, tells where the queue stopped. It carries the tag of its
            // submission and the number of that submission's finished commands.
            const uint32_t marker = vk.readMarker(*queue);
            const auto it = std::find_if(subs.rbegin(), subs.rend(),
                                         [&](const SubmissionCrumb& s) { return s.tag == (marker >> 16); });
            if (it == subs.rend())
            {
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU marker 0x%08X is from none of the last %zu submissions "
                              "(%llu to %llu)",
                              queue->family, queue->index, marker, subs.size(),
                              static_cast<unsigned long long>(subs.front().value),
                              static_cast<unsigned long long>(subs.back().value));
                continue;
            }
            const size_t finished = marker & 0xFFFF;
            if (finished < it->marks.size())
            {
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU markers stop in submission %llu after %zu of %zu commands",
                              queue->family, queue->index, static_cast<unsigned long long>(it->value), finished,
                              it->marks.size());
                show_commands(*it, finished);
            }
            else if (it != subs.rbegin())
            {
                const SubmissionCrumb& next = *std::prev(it);
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU markers finished submission %llu; submission %llu "
                              "finished none of its %zu commands",
                              queue->family, queue->index, static_cast<unsigned long long>(it->value),
                              static_cast<unsigned long long>(next.value), next.marks.size());
                show_commands(next, 0);
            }
            else
            {
                AME_LOG_ERROR("d3d12_xs",
                              "  queue family %u slot %u: GPU markers finished every command up to submission %llu",
                              queue->family, queue->index, static_cast<unsigned long long>(it->value));
            }
        }
    }
} // namespace ame::xbox::d3d12
