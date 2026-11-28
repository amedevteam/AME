#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace ame::nt
{
    enum class ObjectType : uint32_t
    {
        file = 1,
        event = 2,
        mutant = 3,
        semaphore = 4,
        section = 5,
        thread = 6,
        key = 7,
        directory = 8,
        symlink = 9,
        token = 10,
        wait_completion_packet = 11,
    };

    class NtObject
    {
      public:
        explicit NtObject(ObjectType type, std::string name = {}) noexcept
            : type_(type),
              name_(std::move(name))
        {
        }

        virtual ~NtObject() = default;

        NtObject(const NtObject&) = delete;
        NtObject& operator=(const NtObject&) = delete;

        ObjectType type() const noexcept { return type_; }
        const std::string& name() const noexcept { return name_; }

      private:
        ObjectType type_;
        std::string name_{};
    };

    class HandleTable
    {
      public:
        static constexpr uint64_t kFirstHandle = 0x100;
        static constexpr uint64_t kHandleStep = 4;

        HandleTable() = default;
        ~HandleTable() = default;

        HandleTable(const HandleTable&) = delete;
        HandleTable& operator=(const HandleTable&) = delete;

        uint64_t insert(std::shared_ptr<NtObject> obj);
        std::shared_ptr<NtObject> lookup(uint64_t handle) const;

        template <typename T>
        std::shared_ptr<T> lookupAs(uint64_t handle) const
        {
            auto obj = lookup(handle);
            if (!obj)
            {
                return nullptr;
            }
            return std::dynamic_pointer_cast<T>(std::move(obj));
        }

        std::shared_ptr<NtObject> findByName(ObjectType type, const std::string& name) const;

        bool close(uint64_t handle);
        std::optional<uint64_t> duplicate(uint64_t handle);

        size_t count() const;
        void clear();

      private:
        uint64_t allocateHandleLocked();

        mutable std::mutex mutex_{};
        uint64_t next_handle_{kFirstHandle};
        std::unordered_map<uint64_t, std::shared_ptr<NtObject>> entries_{};
    };
} // namespace ame::nt
