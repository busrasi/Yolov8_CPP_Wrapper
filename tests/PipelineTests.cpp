#include "Pipeline.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

using yolov8::ModelFormat;
using namespace yolov8::detail;

void check(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

template <typename Test>
void expectError(Test test, std::string_view message)
{
    try {
        test();
    } catch (const std::exception& error) {
        check(std::string_view(error.what()).find(message) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected an error containing " + std::string(message));
}

void testOnnxPreprocessing()
{
    const cv::Mat source(5, 6, CV_8UC3, cv::Scalar(10, 20, 200));
    const cv::Mat image = source(cv::Rect(1, 1, 4, 2));
    const auto input = preprocess(image, 4, ModelFormat::Onnx);
    validateInputBlob(input.blob, 4);

    check(std::abs(input.blob.ptr<float>(0, 0, 0)[0] - 200.0F / 255.0F) < 1e-6F,
          "ONNX must normalize the red channel into the first plane");
    check(std::abs(input.blob.ptr<float>(0, 2, 0)[0] - 10.0F / 255.0F) < 1e-6F,
          "ONNX must keep the blue channel in the last plane");
    check(input.blob.ptr<float>(0, 0, 2)[0] == 0.0F, "ONNX must pad below the isolated ROI");
    check(input.transform.restore({0.5, 0.5, 4.0, 2.0}) == cv::Rect(0, 0, 4, 2),
          "Boxes must be clipped to the original image bounds");
    check(input.transform.restore({0.0, 2.1, 2.0, 1.0}).empty(),
          "Boxes entirely within bottom padding must be discarded");

    const auto resized = preprocess(cv::Mat(8, 2, CV_8UC3, cv::Scalar()), 4, ModelFormat::Onnx);
    check(resized.transform.restore({0.0, 1.0, 1.0, 2.0}) == cv::Rect(0, 2, 2, 4),
          "Portrait coordinates must invert the ONNX square resize");
}

void testTorchScriptPreprocessing()
{
    const cv::Mat image(3, 5, CV_8UC3, cv::Scalar(20, 35, 40));
    const auto input = preprocess(image, 8, ModelFormat::TorchScript);
    validateInputBlob(input.blob, 8);

    check(input.transform.left == 0 && input.transform.top == 1, "Odd letterbox padding must use its floor offset");
    check(std::abs(input.blob.ptr<float>(0, 0, 0)[0] - 114.0F / 255.0F) < 1e-6F &&
              input.blob.ptr<float>(0, 1, 0)[0] == 0.0F,
          "TorchScript must preserve the original BGR border");
    check(std::abs(input.blob.ptr<float>(0, 0, 1)[0] - 20.0F / 255.0F) < 1e-6F,
          "TorchScript must keep the blue channel in the first plane");
    check(input.transform.restore({1.8, 2.64, 2.8, 3.26}) == cv::Rect(1, 0, 2, 3),
          "Letterbox inverse must use the recorded offset and rounded resize scales");
}

void testPostprocessing()
{
    const int shape[] = {1, 6, 7};
    cv::Mat output(3, shape, CV_32F, cv::Scalar(0));
    const auto setPrediction = [&](int row, const std::array<float, 6>& values) {
        for (int channel = 0; channel < 6; ++channel) {
            output.ptr<float>(0, channel)[row] = values[channel];
        }
    };
    setPrediction(0, {30, 30, 20, 20, 0.95F, 0.1F});
    setPrediction(1, {31, 31, 20, 20, 0.80F, 0.1F}); // Same-class overlap
    setPrediction(2, {31, 31, 20, 20, 0.1F, 0.85F}); // Cross-class overlap
    setPrediction(3, {70, 30, 20, 20, 0.1F, 0.45F}); // On the threshold
    setPrediction(4, {90, 90, 20, 20, 0.70F, 0.1F});
    setPrediction(5, {10, 90, -20, 20, 0.97F, 0.1F});
    setPrediction(6, {std::numeric_limits<float>::quiet_NaN(), 85, 10, 10, 0.99F, 0.1F});

    const ImageTransform transform{{100, 100}, 1, 1, 0, 0};
    const std::vector<std::string> labels{"first", "second"};
    const auto onnx = postprocess(output, transform, labels, 0.45F, 0.5F, ModelFormat::Onnx);
    check(onnx.size() == 2, "ONNX NMS must suppress overlaps across classes");
    check(onnx.front().label == "first" && onnx.front().box == cv::Rect(20, 20, 20, 20) &&
              onnx.back().box == cv::Rect(80, 80, 20, 20),
          "Decode must map the best label and center-sized boxes in score order");

    const auto torch = postprocess(output, transform, labels, 0.45F, 0.5F, ModelFormat::TorchScript);
    check(torch.size() == 3 && torch[1].label == "second" && torch[1].confidence == 0.85F,
          "TorchScript NMS must keep overlaps across classes");
    check(postprocess(output, transform, labels, 1.0F, 0.5F, ModelFormat::TorchScript).empty(),
          "A prediction set with no matching scores must return an empty result");
}

void testValidation()
{
    expectError([] { preprocess({}, 4, ModelFormat::Onnx); }, "CV_8UC3");
    expectError([] { preprocess(cv::Mat(4, 4, CV_8UC1), 4, ModelFormat::Onnx); }, "CV_8UC3");
    expectError([] { validateInputBlob(cv::Mat(4, 4, CV_32F), 4); }, "[1, 3, 4, 4]");
    const int inputShape[] = {1, 3, 4, 4};
    expectError([&] { validateInputBlob(cv::Mat(4, inputShape, CV_8U), 4); }, "CV_8UC1");

    const ImageTransform transform{{100, 100}, 1, 1, 0, 0};
    const std::vector<std::string> labels{"first", "second"};
    const auto decode = [&](const cv::Mat& output) {
        postprocess(output, transform, labels, 0.45F, 0.5F, ModelFormat::Onnx);
    };
    const int valid[] = {1, 6, 20};
    const int transposed[] = {1, 20, 6};
    const int batched[] = {2, 6, 20};
    expectError([&] { decode(cv::Mat(3, valid, CV_64F)); }, "CV_64FC1");
    expectError([&] { decode(cv::Mat(3, transposed, CV_32F)); }, "[1, 20, 6]");
    expectError([&] { decode(cv::Mat(3, batched, CV_32F)); }, "[2, 6, 20]");
}

} // namespace

int main()
{
    try {
        testOnnxPreprocessing();
        testTorchScriptPreprocessing();
        testPostprocessing();
        testValidation();
        std::cout << "Pipeline tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
