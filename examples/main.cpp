#include "yolov8/YoloV8.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

namespace fs = std::filesystem;

struct Arguments {
    fs::path model;
    fs::path input;
    fs::path output;
    fs::path labels;
    yolov8::Options options;
};

constexpr std::string_view usage = R"(Usage:
  yolov8_detect --model FILE --input IMAGE --output IMAGE [options]

Required:
  --model FILE       YOLOv8 .onnx or .torchscript export
  --input IMAGE      Image file readable by OpenCV
  --output IMAGE     Annotated image path, e.g. results/detections.jpg

Options:
  --confidence FLOAT Minimum class score in [0, 1] (ONNX: 0.45, TorchScript: 0.25)
  --nms FLOAT        NMS IoU threshold in [0, 1] (ONNX: 0.50, TorchScript: 0.45)
  --imgsz PIXELS     Square model input size (default: 1280)
  --labels FILE      One class name per line in model order (default: cards and chips)
  --device cpu|cuda  Device (default: cpu; CUDA requires a compatible backend build)
  --help             Show this help

TorchScript models require a build with LibTorch enabled.
)";

float parseThreshold(const std::string& value, std::string_view option)
{
    float threshold = 0.0F;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), threshold);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        !std::isfinite(threshold) || threshold < 0 || threshold > 1) {
        throw std::invalid_argument(std::string(option) + " expects a number in [0, 1].");
    }
    return threshold;
}

int parseInputSize(const std::string& value)
{
    int size = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), size);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || size <= 0) {
        throw std::invalid_argument("--imgsz expects a positive integer.");
    }
    return size;
}

Arguments parseArguments(int argc, char** argv)
{
    Arguments args;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        const auto nextValue = [&]() -> std::string {
            if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
                throw std::invalid_argument("Missing value for " + std::string(option) + ".");
            }
            return argv[++i];
        };
        if (option == "--model") {
            args.model = nextValue();
        } else if (option == "--input") {
            args.input = nextValue();
        } else if (option == "--output") {
            args.output = nextValue();
        } else if (option == "--labels") {
            args.labels = nextValue();
            if (args.labels.empty()) {
                throw std::invalid_argument("--labels expects a file path.");
            }
        } else if (option == "--confidence") {
            args.options.confidenceThreshold = parseThreshold(nextValue(), option);
        } else if (option == "--nms") {
            args.options.nmsThreshold = parseThreshold(nextValue(), option);
        } else if (option == "--imgsz") {
            args.options.inputSize = parseInputSize(nextValue());
        } else if (option == "--device") {
            const auto value = nextValue();
            if (value == "cuda") {
                args.options.device = yolov8::Device::Cuda;
            } else if (value == "cpu") {
                args.options.device = yolov8::Device::Cpu;
            } else {
                throw std::invalid_argument("--device expects cpu or cuda.");
            }
        } else {
            throw std::invalid_argument("Unknown option '" + std::string(option) + "'.");
        }
    }

    if (args.model.empty() || args.input.empty() || args.output.empty()) {
        throw std::invalid_argument("--model, --input and --output are required.");
    }
    std::string extension = args.model.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (extension == ".torchscript") {
        args.options.format = yolov8::ModelFormat::TorchScript;
    } else if (extension != ".onnx") {
        throw std::invalid_argument("--model expects a .onnx or .torchscript file.");
    }
    if (args.output.extension().empty()) {
        throw std::invalid_argument("--output needs an image extension such as .jpg or .png.");
    }
    return args;
}

std::vector<std::string> loadLabels(const fs::path& path)
{
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open class labels '" + path.string() + "'.");
    }
    std::vector<std::string> labels;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) {
            throw std::runtime_error("Blank class label in '" + path.string() + "' at line " +
                                     std::to_string(labels.size() + 1) + ".");
        }
        labels.push_back(line.substr(first, line.find_last_not_of(" \t\r") - first + 1));
    }
    if (input.bad() || labels.empty()) {
        throw std::runtime_error("Could not read class labels from '" + path.string() + "'.");
    }
    return labels;
}

cv::Mat readImage(const fs::path& path)
{
    cv::Mat image;
    try {
        image = cv::imread(path.string(), cv::IMREAD_COLOR);
    } catch (const cv::Exception& error) {
        throw std::runtime_error("Could not read image '" + path.string() + "': " + error.what());
    }
    if (image.empty()) {
        throw std::runtime_error("Could not read image '" + path.string() +
                                 "'. Check that it exists and is a supported image format.");
    }
    return image;
}

void saveImage(const fs::path& path, const cv::Mat& image)
{
    try {
        if (path.has_parent_path()) {
            fs::create_directories(path.parent_path());
        }
        if (cv::imwrite(path.string(), image)) {
            return;
        }
    } catch (const std::exception& error) {
        throw std::runtime_error("Could not save image '" + path.string() + "': " + error.what());
    }
    throw std::runtime_error("Could not save image '" + path.string() + "'. Check the path and permissions.");
}

void run(Arguments args)
{
    if (!args.labels.empty()) {
        args.options.labels = loadLabels(args.labels);
    }
    const yolov8::ModelFormat format = args.options.format;
    yolov8::Detector detector(args.model, std::move(args.options));

    const auto start = std::chrono::steady_clock::now();
    cv::Mat image = readImage(args.input);
    const auto result = detector.infer(image);
    yolov8::drawDetections(image, result.detections);
    saveImage(args.output, image);
    const std::chrono::duration<double, std::milli> imageProcessing =
        std::chrono::steady_clock::now() - start;

    std::cout << std::fixed << std::setprecision(2)
              << (format == yolov8::ModelFormat::Onnx ? "OpenCV DNN / ONNX\n" : "LibTorch / TorchScript\n")
              << "Model load:       " << detector.modelLoadMs() << " ms\n"
              << "Preprocessing:    " << result.preprocessingMs << " ms\n"
              << "Model forward:    " << result.forwardMs << " ms\n"
              << "Postprocessing:   " << result.postprocessingMs << " ms\n"
              << "Inference total:  " << result.inferenceMs << " ms\n"
              << "Image read to save: " << imageProcessing.count() << " ms\n"
              << "Detections: " << result.detections.size() << '\n'
              << "Saved: " << args.output.string() << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }

    Arguments args;
    try {
        args = parseArguments(argc, argv);
    } catch (const std::invalid_argument& error) {
        std::cerr << "Error: " << error.what() << "\nRun with --help for usage.\n";
        return 2;
    }

    try {
        run(std::move(args));
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
