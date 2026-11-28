#include "nt/handle_table.hpp"

#include <utility>

namespace ame::nt
{
    uint64_t HandleTable::allocateHandleLocked()
    {
        uint64_t candidate = next_handle_;
        while (candidate == 0 || entries_.contains(candidate))
        {
            candidate += kHandleStep;
            if (candidate == 0)
            {
                candidate = kFirstHandle;
            }
        }
        next_handle_ = candidate + kHandleStep;
        if (next_handle_ == 0)
        {
            next_handle_ = kFirstHandle;
        }
        return candidate;
    }

    uint64_t HandleTable::insert(std::shared_ptr<NtObject> obj)
    {
        if (!obj)
        {
            return 0;
        }
        std::lock_guard lock(mutex_);
        const uint64_t h = allocateHandleLocked();
        entries_.emplace(h, std::move(obj));
        return h;
    }

    std::shared_ptr<NtObject> HandleTable::lookup(uint64_t handle) const
    {
        if (handle == 0 || (handle & 3ULL) != 0)
        {
            return nullptr;
        }
        std::lock_guard lock(mutex_);
        auto it = entries_.find(handle);
        return it != entries_.end() ? it->second : nullptr;
    }

    std::shared_ptr<NtObject> HandleTable::findByName(ObjectType type, const std::string& name) const
    {
        if (name.empty())
        {
            return nullptr;
        }
        std::lock_guard lock(mutex_);
        for (const auto& [handle, obj] : entries_)
        {
            (void)handle;
            if (obj && obj->type() == type && obj->name() == name)
            {
                return obj;
            }
        }
        return nullptr;
    }

    bool HandleTable::close(uint64_t handle)
    {
        if (handle == 0 || (handle & 3ULL) != 0)
        {
            return false;
        }
        std::shared_ptr<NtObject> removed;
        {
            std::lock_guard lock(mutex_);
            auto it = entries_.find(handle);
            if (it == entries_.end())
            {
                return false;
            }
            removed = std::move(it->second);
            entries_.erase(it);
        }
        // Release object outside HandleTable lock to prevent lock-order inversions in destructors.
        removed.reset();
        return true;
    }

    std::optional<uint64_t> HandleTable::duplicate(uint64_t handle)
    {
        std::lock_guard lock(mutex_);
        auto it = entries_.find(handle);
        if (it == entries_.end())
        {
            return std::nullopt;
        }
        const uint64_t new_handle = allocateHandleLocked();
        entries_.emplace(new_handle, it->second);
        return new_handle;
    }

    size_t HandleTable::count() const
    {
        std::lock_guard lock(mutex_);
        return entries_.size();
    }

    void HandleTable::clear()
    {
        std::unordered_map<uint64_t, std::shared_ptr<NtObject>> old;
        {
            std::lock_guard lock(mutex_);
            old.swap(entries_);
        }
        old.clear();
    }
} // namespace ame::nt
