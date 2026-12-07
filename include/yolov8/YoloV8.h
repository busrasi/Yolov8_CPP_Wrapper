#pragma once

#include <opencv2/core.hpp>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace yolov8 {

enum class ModelFormat { Onnx, TorchScript };
enum class Device { Cpu, Cuda };

struct Options {
    ModelFormat format = ModelFormat::Onnx;
    Device device = Device::Cpu;
    int inputSize = 1280;
    std::optional<float> confidenceThreshold;
    std::optional<float> nmsThreshold;
    // An empty list selects the original 53 playing-card and chip labels.
    std::vector<std::string> labels;
};

struct Detection {
    int classId;
    std::string label;
    float confidence;
    cv::Rect box;
};

struct InferenceResult {
    std::vector<Detection> detections;
    double preprocessingMs;
    double forwardMs;
    double postprocessingMs;
    double inferenceMs;
};

class Detector {
public:
    explicit Detector(const std::filesystem::path& modelPath, Options options = {});
    ~Detector();

    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    double modelLoadMs() const noexcept;
    // Accepts a nonempty CV_8UC3 BGR image. Serialize calls on the same detector.
    InferenceResult infer(const cv::Mat& image);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void drawDetections(cv::Mat& image, const std::vector<Detection>& detections);

} // namespace yolov8
