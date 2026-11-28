#include "platform/host_input.hpp"

#include <algorithm>
#include <utility>

namespace ame::platform
{
    uint64_t inputTimestampUs() noexcept
    {
        static const auto epoch = std::chrono::steady_clock::now();
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - epoch).count());
    }

    uint32_t InputHub::connect(InputDeviceDesc desc)
    {
        std::lock_guard lock(mutex_);
        desc.id = next_device_id_++;
        desc.connected = true;
        devices_.push_back(DeviceEntry{std::move(desc), {}});
        const uint32_t id = devices_.back().desc.id;
        ++generation_;
        device_cv_.notify_all();
        return id;
    }

    void InputHub::disconnect(uint32_t device)
    {
        std::lock_guard lock(mutex_);
        auto* d = findLocked(device);
        if (!d || !d->desc.connected)
        {
            return;
        }
        d->desc.connected = false;
        d->history.clear();
        ++generation_;
        device_cv_.notify_all();
    }

    void InputHub::push(uint32_t device, const GamepadState& state)
    {
        InputSnapshot snap{};
        snap.gamepad = state;
        std::lock_guard lock(mutex_);
        pushLocked(device, snap);
    }

    void InputHub::push(uint32_t device, const KeyboardState& state)
    {
        InputSnapshot snap{};
        snap.keyboard = state;
        std::lock_guard lock(mutex_);
        pushLocked(device, snap);
    }

    void InputHub::push(uint32_t device, const MouseState& state)
    {
        InputSnapshot snap{};
        snap.mouse = state;
        std::lock_guard lock(mutex_);
        pushLocked(device, snap);
    }

    void InputHub::pushLocked(uint32_t device, InputSnapshot snap)
    {
        auto* d = findLocked(device);
        if (!d || !d->desc.connected)
        {
            return;
        }
        snap.sequence = next_sequence_++;
        snap.timestamp_us = inputTimestampUs();
        snap.device = device;
        snap.kind = d->desc.kind;
        d->history.push_back(snap);
        if (observer_)
        {
            observer_(snap, d->desc);
        }
        while (d->history.size() > 1 && (d->history.size() > kMaxHistoryPerDevice ||
                                         snap.timestamp_us - d->history.front().timestamp_us > kHistoryWindowUs))
        {
            d->history.pop_front();
        }
    }

    void InputHub::setObserver(Observer fn)
    {
        std::lock_guard lock(mutex_);
        observer_ = std::move(fn);
    }

    std::vector<std::pair<uint32_t, RumbleState>> InputHub::takeRumbleRequests()
    {
        std::lock_guard lock(mutex_);
        return std::exchange(rumble_requests_, {});
    }

    void InputHub::requestRumble(uint32_t device, const RumbleState& state)
    {
        std::lock_guard lock(mutex_);
        for (auto& [id, pending] : rumble_requests_)
        {
            if (id == device)
            {
                pending = state;
                return;
            }
        }
        rumble_requests_.emplace_back(device, state);
    }

    std::vector<InputDeviceDesc> InputHub::devices() const
    {
        std::lock_guard lock(mutex_);
        std::vector<InputDeviceDesc> out;
        out.reserve(devices_.size());
        for (const auto& d : devices_)
        {
            out.push_back(d.desc);
        }
        return out;
    }

    std::optional<InputDeviceDesc> InputHub::device(uint32_t id) const
    {
        std::lock_guard lock(mutex_);
        const auto* d = findLocked(id);
        if (!d)
        {
            return std::nullopt;
        }
        return d->desc;
    }

    uint64_t InputHub::deviceGeneration() const
    {
        std::lock_guard lock(mutex_);
        return generation_;
    }

    uint64_t InputHub::waitDeviceChange(uint64_t seen, std::chrono::milliseconds timeout) const
    {
        std::unique_lock lock(mutex_);
        const uint64_t wakes = wake_count_;
        device_cv_.wait_for(lock, timeout, [&] { return generation_ != seen || wake_count_ != wakes; });
        return generation_;
    }

    void InputHub::wakeWaiters()
    {
        std::lock_guard lock(mutex_);
        ++wake_count_;
        device_cv_.notify_all();
    }

    bool InputHub::matches(const DeviceEntry& d, InputKindMask kinds, uint32_t device) const noexcept
    {
        return d.desc.connected && (kinds & inputKindBit(d.desc.kind)) != 0 && (device == 0 || d.desc.id == device);
    }

    std::optional<InputSnapshot> InputHub::current(InputKindMask kinds, uint32_t device) const
    {
        std::lock_guard lock(mutex_);
        const InputSnapshot* best = nullptr;
        for (const auto& d : devices_)
        {
            if (matches(d, kinds, device) && !d.history.empty() &&
                (!best || d.history.back().sequence > best->sequence))
            {
                best = &d.history.back();
            }
        }
        return best ? std::optional<InputSnapshot>(*best) : std::nullopt;
    }

    std::optional<InputSnapshot> InputHub::next(uint64_t after_sequence, InputKindMask kinds,
                                                  uint32_t device) const
    {
        std::lock_guard lock(mutex_);
        const InputSnapshot* best = nullptr;
        for (const auto& d : devices_)
        {
            if (!matches(d, kinds, device))
            {
                continue;
            }
            auto it = std::upper_bound(d.history.begin(), d.history.end(), after_sequence,
                                       [](uint64_t seq, const InputSnapshot& s) { return seq < s.sequence; });
            if (it != d.history.end() && (!best || it->sequence < best->sequence))
            {
                best = &*it;
            }
        }
        return best ? std::optional<InputSnapshot>(*best) : std::nullopt;
    }

    std::optional<InputSnapshot> InputHub::previous(uint64_t before_sequence, InputKindMask kinds,
                                                      uint32_t device) const
    {
        std::lock_guard lock(mutex_);
        const InputSnapshot* best = nullptr;
        for (const auto& d : devices_)
        {
            if (!matches(d, kinds, device))
            {
                continue;
            }
            auto it = std::lower_bound(d.history.begin(), d.history.end(), before_sequence,
                                       [](const InputSnapshot& s, uint64_t seq) { return s.sequence < seq; });
            if (it != d.history.begin())
            {
                --it;
                if (!best || it->sequence > best->sequence)
                {
                    best = &*it;
                }
            }
        }
        return best ? std::optional<InputSnapshot>(*best) : std::nullopt;
    }

    bool InputHub::inHistory(uint32_t device, uint64_t sequence) const
    {
        std::lock_guard lock(mutex_);
        const auto* d = findLocked(device);
        return d && d->desc.connected && !d->history.empty() && d->history.front().sequence <= sequence;
    }

    InputHub::DeviceEntry* InputHub::findLocked(uint32_t id)
    {
        for (auto& d : devices_)
        {
            if (d.desc.id == id)
            {
                return &d;
            }
        }
        return nullptr;
    }

    const InputHub::DeviceEntry* InputHub::findLocked(uint32_t id) const
    {
        for (const auto& d : devices_)
        {
            if (d.desc.id == id)
            {
                return &d;
            }
        }
        return nullptr;
    }
} // namespace ame::platform
