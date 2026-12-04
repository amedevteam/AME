#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

namespace ame
{
    // What a writer left in a span: bytes it reported exactly, or bytes that may have changed in ways nobody
    // reported (a write seen only by page, or by another view of the memory).
    enum class SpanState : uint8_t
    {
        written,
        unknown,
    };

    struct CoveredSpan
    {
        uint64_t start{0};
        uint64_t end{0};
        uint64_t version{0}; // the writer's version; compares only with versions from the same writer domain
        SpanState state{SpanState::written};
    };

    // Sorted, disjoint [start, end) spans, each with the version and state of its last writer. A later write over a
    // span replaces the covered part only; touching spans with the same version and state merge.
    class SpanCoverage
    {
      public:
        void write(uint64_t start, uint64_t end, uint64_t version, SpanState state = SpanState::written)
        {
            if (end <= start)
            {
                return;
            }
            cut(start);
            cut(end);
            auto it = map_.lower_bound(start);
            while (it != map_.end() && it->first < end)
            {
                it = map_.erase(it);
            }
            it = map_.emplace_hint(it, start, Entry{end, version, state});
            // Merge with the neighbours a write of the same writer version left.
            if (auto next = std::next(it);
                next != map_.end() && next->first == end && next->second.version == version &&
                next->second.state == state)
            {
                it->second.end = next->second.end;
                map_.erase(next);
            }
            if (it != map_.begin())
            {
                auto prev = std::prev(it);
                if (prev->second.end == start && prev->second.version == version && prev->second.state == state)
                {
                    prev->second.end = it->second.end;
                    map_.erase(it);
                }
            }
        }

        // The spans overlapping [start, end) written after `after_version`, clipped to it.
        std::vector<CoveredSpan> since(uint64_t after_version, uint64_t start = 0, uint64_t end = UINT64_MAX) const
        {
            std::vector<CoveredSpan> out;
            if (end <= start)
            {
                return out;
            }
            auto it = map_.upper_bound(start);
            if (it != map_.begin() && std::prev(it)->second.end > start)
            {
                --it;
            }
            for (; it != map_.end() && it->first < end; ++it)
            {
                const Entry& e = it->second;
                if (e.version > after_version)
                {
                    out.push_back({std::max(it->first, start), std::min(e.end, end), e.version, e.state});
                }
            }
            return out;
        }

        // Forgets the spans written at or before `version` (a consumer has them).
        void dropThrough(uint64_t version)
        {
            for (auto it = map_.begin(); it != map_.end();)
            {
                it = it->second.version <= version ? map_.erase(it) : std::next(it);
            }
        }

        bool empty() const noexcept { return map_.empty(); }
        size_t size() const noexcept { return map_.size(); }
        void clear() noexcept { map_.clear(); }

      private:
        struct Entry
        {
            uint64_t end{0};
            uint64_t version{0};
            SpanState state{SpanState::written};
        };

        // Splits the span holding `at` so that a span starts there.
        void cut(uint64_t at)
        {
            auto it = map_.upper_bound(at);
            if (it == map_.begin())
            {
                return;
            }
            --it;
            if (it->first < at && it->second.end > at)
            {
                Entry tail = it->second;
                it->second.end = at;
                map_.emplace_hint(std::next(it), at, tail);
            }
        }

        std::map<uint64_t, Entry> map_{};
    };
} // namespace ame
