#include "p3/runtime.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::invalid_argument("usage: p3-replay MODEL.onnx VERSION cpu|cuda CLIP.rgb TIMESTAMP_SECONDS");
        std::string dev = argv[3];
        if (dev != "cpu" && dev != "cuda") throw std::invalid_argument("unknown device");
        p3::Runtime runtime(argv[1], argv[2], dev == "cuda" ? p3::Device::cuda : p3::Device::cpu);
        std::ifstream stream(argv[4], std::ios::binary);
        std::array<std::uint8_t, p3::Runtime::input_bytes> buffer{};
        if (!stream.read(reinterpret_cast<char*>(buffer.data()), buffer.size()) ||
            stream.peek() != std::ifstream::traits_type::eof())
            throw std::invalid_argument("clip must contain exactly one packed RGB tensor");
        std::string timestamp(argv[5]);
        std::size_t consumed = 0;
        auto seconds = std::stod(timestamp, &consumed);
        if (consumed != timestamp.size()) throw std::invalid_argument("invalid timestamp");
        auto p = runtime.submit(buffer.data(), buffer.size(), 0, seconds);
        std::cout << std::setprecision(9) << p.logits[0] << ' ' << p.logits[1] << ' '
                  << p.logits[2] << ' ' << p.class_index << ' ' << p.confidence << ' '
                  << p.observation_s << ' ' << p.latency_ms << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
