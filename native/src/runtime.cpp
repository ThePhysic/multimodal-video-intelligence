#include "p3/runtime.hpp"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace p3 {
namespace {
Ort::SessionOptions options(Device device) {
    Ort::SessionOptions result;
    result.SetIntraOpNumThreads(1);
    if (device == Device::cuda) {
        const auto& api = Ort::GetApi();
        OrtCUDAProviderOptionsV2* raw = nullptr;
        Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
        std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)>
            gpu(raw, api.ReleaseCUDAProviderOptions);
        const char* key = "use_tf32";
        const char* value = "0";
        Ort::ThrowOnError(api.UpdateCUDAProviderOptions(gpu.get(), &key, &value, 1));
        result.AppendExecutionProvider_CUDA_V2(*gpu);
        result.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    }
    return result;
}
}
struct Runtime::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "p3"};
    Ort::Session session;
    std::string model_version;
    std::mutex mutex;
    std::atomic<std::uint64_t> completed{0};
    std::array<float, pixels> input{};
    std::array<float, 3> output{};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> input_shape{1, 8, 64, 64};
    std::array<int64_t, 2> output_shape{1, 3};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory, input.data(), input.size(), input_shape.data(), input_shape.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        memory, output.data(), output.size(), output_shape.data(), output_shape.size());

    Impl(const std::string& path, std::string version, Device device)
        : session(env, path.c_str(), options(device)), model_version(std::move(version)) {
        Ort::AllocatorWithDefaultOptions allocator;
        if (model_version.empty() || session.GetInputCount() != 1 || session.GetOutputCount() != 1 ||
            std::string(session.GetInputNameAllocated(0, allocator).get()) != "clips" ||
            std::string(session.GetOutputNameAllocated(0, allocator).get()) != "logits")
            throw std::invalid_argument("expected versioned clips to logits model");
        validate_tensor(session.GetInputTypeInfo(0), {1, 8, 64, 64});
        validate_tensor(session.GetOutputTypeInfo(0), {1, 3});
    }
    static void validate_tensor(const Ort::TypeInfo& info, std::vector<int64_t> expected) {
        auto tensor = info.GetTensorTypeAndShapeInfo();
        auto shape = tensor.GetShape();
        if (!shape.empty() && shape.front() == -1) shape.front() = 1;
        if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape != expected)
            throw std::invalid_argument("incompatible model shape or dtype");
    }
};
Runtime::Runtime(const std::string& path, std::string version, Device device)
    : impl_(std::make_unique<Impl>(path, std::move(version), device)) {}
Runtime::~Runtime() = default;
std::uint64_t Runtime::completed() const { return impl_->completed.load(); }

Prediction Runtime::submit(const std::uint8_t* rgb, std::size_t bytes,
                           std::uint64_t frame_id, double observation_s) {
    if (!rgb || bytes != input_bytes || !std::isfinite(observation_s))
        throw std::invalid_argument("expected 8 contiguous 64x64 RGB frames and a finite timestamp");
    auto begin = std::chrono::steady_clock::now();
    std::lock_guard lock(impl_->mutex);
    for (std::size_t i = 0; i < pixels; ++i)
        impl_->input[i] = (rgb[3*i] + rgb[3*i+1] + rgb[3*i+2]) / 765.0f;
    const char* in_name = "clips";
    const char* out_name = "logits";
    impl_->session.Run(Ort::RunOptions{nullptr}, &in_name, &impl_->input_tensor, 1,
                       &out_name, &impl_->output_tensor, 1);
    const auto logits = impl_->output;
    if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite model logits");
    auto best = std::max_element(logits.begin(), logits.end());
    float sum = 0;
    for (float x : logits) sum += std::exp(x - *best);
    double latency = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    ++impl_->completed;
    return {frame_id, observation_s, impl_->model_version, logits,
            static_cast<std::size_t>(best - logits.begin()), 1.0f / sum, latency};
}
}
