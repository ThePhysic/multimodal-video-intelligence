#include "p3/runtime.hpp"
#include <array>
#include <cmath>
#include <future>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::array<std::uint8_t, p3::Runtime::input_bytes> rgb{};
    p3::Runtime runtime(argv[1], "sdk-test", p3::Device::cpu);
    try {
        runtime.submit(nullptr, rgb.size(), 0, 0);
        return 1;
    } catch (const std::invalid_argument&) {}
    auto submit = [&](int id) { return runtime.submit(rgb.data(), rgb.size(), id, id*0.02); };
    auto first = std::async(std::launch::async, submit, 1);
    auto second = std::async(std::launch::async, submit, 2);
    const auto a = first.get(), b = second.get();
    return !(a.frame_id == 1 && b.frame_id == 2 && b.observation_s == 0.04 &&
             a.logits == b.logits && a.model_version == "sdk-test" && runtime.completed() == 2);
}
