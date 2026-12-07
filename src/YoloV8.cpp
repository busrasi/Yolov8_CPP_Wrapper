#include "yolov8/YoloV8.h"

#include "Pipeline.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#ifdef YOLOV8_WITH_TORCHSCRIPT
#include <ATen/ops/from_blob.h>
#include <c10/core/InferenceMode.h>
#include <torch/cuda.h>
#include <torch/script.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace yolov8 {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::vector<std::string> playingCardLabels()
{
    return {
        "2c_s", "2d_s", "2h_s", "2s_s", "3c_s", "3d_s", "3h_s", "3s_s",
        "4c_s", "4d_s", "4h_s", "4s_s", "5c_s", "5d_s", "5h_s", "5s_s",
        "6c_s", "6d_s", "6h_s", "6s_s", "7c_s", "7d_s", "7h_s", "7s_s",
        "8c_s", "8d_s", "8h_s", "8s_s", "9c_s", "9d_s", "9h_s", "9s_s",
        "Tc_s", "Td_s", "Th_s", "Ts_s", "Jc_s", "Jd_s", "Jh_s", "Js_s",
        "Qc_s", "Qd_s", "Qh_s", "Qs_s", "Kc_s", "Kd_s", "Kh_s", "Ks_s",
        "Ac_s", "Ad_s", "Ah_s", "As_s", "chips"
    };
}

bool validThreshold(float value)
{
    return std::isfinite(value) && value >= 0.0F && value <= 1.0F;
}

const char* formatName(ModelFormat format)
{
    return format == ModelFormat::Onnx ? "ONNX" : "TorchScript";
}

} // namespace

struct Detector::Impl {
    Impl(const std::filesystem::path& path, Options configuration)
        : modelPath(path), options(std::move(configuration)),
          confidenceThreshold(options.confidenceThreshold.value_or(
              options.format == ModelFormat::Onnx ? 0.45F : 0.25F)),
          nmsThreshold(options.nmsThreshold.value_or(
              options.format == ModelFormat::Onnx ? 0.50F : 0.45F))
    {
        if (options.inputSize <= 0) {
            throw std::invalid_argument("Model input size must be a positive integer.");
        }
        if (!validThreshold(confidenceThreshold) || !validThreshold(nmsThreshold)) {
            throw std::invalid_argument("Confidence and NMS thresholds must be between 0 and 1.");
        }
        if (options.labels.empty()) {
            options.labels = playingCardLabels();
        }
        if (options.labels.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() - 4) ||
            std::any_of(options.labels.begin(), options.labels.end(), [](const std::string& label) {
                return label.find_first_not_of(" \t\r\n") == std::string::npos;
            })) {
            throw std::invalid_argument("Provide a nonblank label for each output class.");
        }

        const auto start = Clock::now();
        try {
            if (!std::filesystem::is_regular_file(modelPath)) {
                throw std::runtime_error("File does not exist or is not a regular file.");
            }
            if (options.format == ModelFormat::Onnx) {
                loadOnnx();
            } else {
                loadTorchScript();
            }
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("Could not load ") + formatName(options.format) +
                                     " model '" + modelPath.string() + "': " + error.what());
        }
        loadMs = milliseconds(start, Clock::now());
    }

    void loadOnnx()
    {
        const bool cuda = options.device == Device::Cuda;
        if (cuda) {
            const auto targets = cv::dnn::getAvailableTargets(cv::dnn::DNN_BACKEND_CUDA);
            if (std::find(targets.begin(), targets.end(), cv::dnn::DNN_TARGET_CUDA) == targets.end()) {
                throw std::runtime_error("CUDA requires an OpenCV DNN CUDA build and an available GPU.");
            }
        }

        net = cv::dnn::readNetFromONNX(modelPath.string());
        if (net.empty()) {
            throw std::runtime_error("OpenCV DNN returned an empty network.");
        }
        net.setPreferableBackend(cuda ? cv::dnn::DNN_BACKEND_CUDA : cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cuda ? cv::dnn::DNN_TARGET_CUDA : cv::dnn::DNN_TARGET_CPU);
        const auto outputNames = net.getUnconnectedOutLayersNames();
        if (outputNames.size() != 1) {
            throw std::runtime_error("Expected one detection output, found " +
                                     std::to_string(outputNames.size()) + ".");
        }
        outputName = outputNames.front();
    }

    void loadTorchScript()
    {
#ifdef YOLOV8_WITH_TORCHSCRIPT
        if (options.device == Device::Cuda) {
            if (!torch::cuda::is_available()) {
                throw std::runtime_error("CUDA requires a CUDA-enabled LibTorch package and an available GPU.");
            }
            torchDevice = c10::Device(c10::kCUDA, 0);
        }
        module = torch::jit::load(modelPath.string(), torchDevice);
        module.eval();
        module.to(at::kFloat);
#else
        throw std::runtime_error("Configure with -DYOLOV8_WITH_TORCHSCRIPT=ON and provide LibTorch.");
#endif
    }

#ifdef YOLOV8_WITH_TORCHSCRIPT
    at::Tensor forwardTorchScript(cv::Mat& blob)
    {
        const c10::InferenceMode inferenceMode;
        const int size = options.inputSize;
        const auto input = at::from_blob(blob.data, {1, 3, size, size}, at::kFloat).to(torchDevice);
        const auto value = module.forward({input});
        if (!value.isTensor()) {
            throw std::runtime_error("Expected one output tensor from the TorchScript forward method.");
        }

        auto output = value.toTensor();
        if (!output.defined() || output.scalar_type() != at::kFloat || output.layout() != at::kStrided ||
            output.dim() != 3 || output.size(0) != 1 ||
            output.size(1) != 4 + static_cast<std::int64_t>(options.labels.size()) ||
            output.size(2) <= 0 || output.size(2) > std::numeric_limits<int>::max()) {
            std::ostringstream error;
            error << "Expected a dense float32 detection tensor [1, " << 4 + options.labels.size()
                  << ", N] for " << options.labels.size() << " labels";
            if (output.defined()) {
                error << ", received " << output.sizes() << ' ' << output.scalar_type();
            }
            error << ". Check the label order/count and export with embedded NMS disabled.";
            throw std::runtime_error(error.str());
        }
        return output.cpu().contiguous();
    }
#endif

    std::filesystem::path modelPath;
    Options options;
    float confidenceThreshold;
    float nmsThreshold;
    double loadMs = 0.0;
    cv::dnn::Net net;
    std::string outputName;
#ifdef YOLOV8_WITH_TORCHSCRIPT
    torch::jit::Module module;
    c10::Device torchDevice{c10::kCPU};
#endif
};

Detector::Detector(const std::filesystem::path& modelPath, Options options)
    : impl_(std::make_unique<Impl>(modelPath, std::move(options)))
{
}

Detector::~Detector() = default;

double Detector::modelLoadMs() const noexcept
{
    return impl_->loadMs;
}

InferenceResult Detector::infer(const cv::Mat& image)
{
    auto& model = *impl_;
    const auto& options = model.options;
    try {
        const auto start = Clock::now();
        auto input = detail::preprocess(image, options.inputSize, options.format);
        detail::validateInputBlob(input.blob, options.inputSize);

        const auto preprocessed = Clock::now();
#ifdef YOLOV8_WITH_TORCHSCRIPT
        at::Tensor torchOutput;
#endif
        cv::Mat predictions;
        if (options.format == ModelFormat::Onnx) {
            model.net.setInput(input.blob);
            predictions = model.net.forward(model.outputName);
        }
#ifdef YOLOV8_WITH_TORCHSCRIPT
        else {
            torchOutput = model.forwardTorchScript(input.blob);
            const int shape[] = {1, static_cast<int>(torchOutput.size(1)),
                                 static_cast<int>(torchOutput.size(2))};
            predictions = cv::Mat(3, shape, CV_32F, torchOutput.data_ptr<float>());
        }
#endif
        const auto forwarded = Clock::now();
        auto detections = detail::postprocess(predictions, input.transform, options.labels,
                                             model.confidenceThreshold, model.nmsThreshold,
                                             options.format);
        const auto end = Clock::now();
        return {std::move(detections), milliseconds(start, preprocessed),
                milliseconds(preprocessed, forwarded), milliseconds(forwarded, end),
                milliseconds(start, end)};
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(formatName(options.format)) + " inference failed for '" +
                                 model.modelPath.string() + "' with " + std::to_string(options.inputSize) +
                                 " x " + std::to_string(options.inputSize) + " input: " + error.what());
    }
}

void drawDetections(cv::Mat& image, const std::vector<Detection>& detections)
{
    const int thickness = std::max(1, std::max(image.cols, image.rows) / 650);
    const double fontScale = std::clamp(std::max(image.cols, image.rows) / 1200.0, 0.45, 1.5);
    const cv::Rect bounds({}, image.size());
    for (const auto& detection : detections) {
        const cv::Rect box = detection.box & bounds;
        if (box.empty()) {
            continue;
        }

        // Use the same color for a class across images and runs.
        const auto id = static_cast<unsigned>(detection.classId);
        const cv::Scalar color(100 + (53 * id + 48) % 156, 100 + (97 * id + 116) % 156,
                               100 + (151 * id + 72) % 156);
        const std::string text = cv::format("%s %.2f", detection.label.c_str(), detection.confidence);
        constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(text, font, fontScale, thickness, &baseline);
        const int padding = 2 * thickness;
        const int labelWidth = textSize.width + 2 * padding;
        const int labelHeight = textSize.height + baseline + 2 * padding;
        const int left = std::min(box.x, std::max(0, image.cols - labelWidth));
        const int top = box.y >= labelHeight ? box.y - labelHeight : box.y;

        cv::rectangle(image, box, color, thickness + 1, cv::LINE_AA);
        cv::rectangle(image, cv::Rect(left, top, labelWidth, labelHeight) & bounds, color, cv::FILLED);
        cv::putText(image, text, {left + padding, top + padding + textSize.height}, font, fontScale,
                    cv::Scalar(15, 15, 15), thickness, cv::LINE_AA);
    }
}

} // namespace yolov8
