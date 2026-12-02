#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace p3 {
enum class Device { cpu, cuda };
struct Prediction {
    std::uint64_t frame_id;
    double observation_s;
    std::string model_version;
    std::array<float, 3> logits;
    std::size_t class_index;
    float confidence;
    double latency_ms;
};

// Submit eight consecutive resized frames. Each session serializes concurrent
// submissions. The caller owns the packed RGB buffer until submit returns.
class Runtime {
public:
    static constexpr std::size_t pixels = 8 * 64 * 64;
    static constexpr std::size_t input_bytes = 3 * pixels;
    Runtime(const std::string& path, std::string version, Device device);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Prediction submit(const std::uint8_t* rgb, std::size_t bytes,
                      std::uint64_t frame_id, double observation_s);
    std::uint64_t completed() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
