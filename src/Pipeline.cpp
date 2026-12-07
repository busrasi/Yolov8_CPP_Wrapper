#include "Pipeline.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace yolov8::detail {
namespace {

struct Candidate {
    cv::Rect2d box;
    float score;
    int classId;
    int index;
};

std::string describeTensor(const cv::Mat& tensor)
{
    std::ostringstream description;
    description << '[';
    for (int axis = 0; axis < tensor.dims; ++axis) {
        description << (axis == 0 ? "" : ", ") << tensor.size[axis];
    }
    description << "] " << cv::typeToString(tensor.type());
    return description.str();
}

} // namespace

cv::Rect ImageTransform::restore(const cv::Rect2d& box) const
{
    const auto x = [&](double value) {
        return std::clamp((value - left) / scaleX, 0.0, static_cast<double>(originalSize.width));
    };
    const auto y = [&](double value) {
        return std::clamp((value - top) / scaleY, 0.0, static_cast<double>(originalSize.height));
    };

    const double x1 = x(box.x);
    const double y1 = y(box.y);
    const double x2 = x(box.x + box.width);
    const double y2 = y(box.y + box.height);
    if (x2 <= x1 || y2 <= y1) {
        return {};
    }

    return {cv::Point(static_cast<int>(std::floor(x1)), static_cast<int>(std::floor(y1))),
            cv::Point(static_cast<int>(std::ceil(x2)), static_cast<int>(std::ceil(y2)))};
}

PreparedInput preprocess(const cv::Mat& image, int inputSize, ModelFormat format)
{
    if (image.empty() || image.dims != 2 || image.type() != CV_8UC3) {
        throw std::invalid_argument("Expected a nonempty CV_8UC3 BGR image.");
    }

    const cv::Size size(inputSize, inputSize);
    const int longestSide = std::max(image.cols, image.rows);
    const double scale = static_cast<double>(inputSize) / longestSide;
    ImageTransform transform{image.size(), scale, scale, 0, 0};
    cv::Mat padded;
    const bool useRgb = format == ModelFormat::Onnx;

    if (useRgb) {
        cv::copyMakeBorder(image, padded, 0, longestSide - image.rows, 0, longestSide - image.cols,
                           cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar());
    } else {
        const int width = std::clamp(static_cast<int>(std::round(image.cols * scale)), 1, inputSize);
        const int height = std::clamp(static_cast<int>(std::round(image.rows * scale)), 1, inputSize);
        cv::Mat resized;
        cv::resize(image, resized, {width, height}, 0, 0, cv::INTER_AREA);
        transform = {image.size(), static_cast<double>(width) / image.cols,
                     static_cast<double>(height) / image.rows,
                     (inputSize - width) / 2, (inputSize - height) / 2};
        // Match the BGR padding value used by the original TorchScript path.
        cv::copyMakeBorder(resized, padded, transform.top, inputSize - height - transform.top,
                           transform.left, inputSize - width - transform.left,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 0, 0));
    }

    return {cv::dnn::blobFromImage(padded, 1.0 / 255.0, size, cv::Scalar(), useRgb, false, CV_32F),
            transform};
}

void validateInputBlob(const cv::Mat& blob, int inputSize)
{
    if (blob.type() != CV_32FC1 || blob.dims != 4 || blob.size[0] != 1 || blob.size[1] != 3 ||
        blob.size[2] != inputSize || blob.size[3] != inputSize || !blob.isContinuous()) {
        throw std::runtime_error("Expected a contiguous float32 input tensor [1, 3, " +
                                 std::to_string(inputSize) + ", " + std::to_string(inputSize) +
                                 "], received " + describeTensor(blob) + ".");
    }
}

std::vector<Detection> postprocess(const cv::Mat& predictions, const ImageTransform& transform,
                                   const std::vector<std::string>& labels, float confidenceThreshold,
                                   float nmsThreshold, ModelFormat format)
{
    const int classCount = static_cast<int>(labels.size());
    if (predictions.type() != CV_32FC1 || predictions.dims != 3 || predictions.size[0] != 1 ||
        predictions.size[1] != 4 + classCount || predictions.size[2] <= 0) {
        throw std::runtime_error("Expected a float32 detection tensor [1, " +
                                 std::to_string(4 + classCount) + ", N] for " +
                                 std::to_string(classCount) + " labels, received " +
                                 describeTensor(predictions) + ". Check the label order/count and "
                                 "export a YOLOv8 detection model with embedded NMS disabled.");
    }

    const bool classAware = format == ModelFormat::TorchScript;
    std::vector<std::vector<Candidate>> groups(classAware ? labels.size() : 1);
    const int count = predictions.size[2];
    for (int index = 0; index < count; ++index) {
        float score = confidenceThreshold;
        int classId = -1;
        for (int label = 0; label < classCount; ++label) {
            const float value = predictions.ptr<float>(0, 4 + label)[index];
            if (std::isfinite(value) && value > score) {
                score = value;
                classId = label;
            }
        }
        if (classId < 0) {
            continue;
        }

        const double x = predictions.ptr<float>(0, 0)[index];
        const double y = predictions.ptr<float>(0, 1)[index];
        const double width = predictions.ptr<float>(0, 2)[index];
        const double height = predictions.ptr<float>(0, 3)[index];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(width) || !std::isfinite(height) ||
            width <= 0 || height <= 0) {
            continue;
        }

        groups[classAware ? classId : 0].push_back({{x - width / 2, y - height / 2, width, height},
                                                    score, classId, index});
    }

    std::vector<Candidate> kept;
    for (const auto& group : groups) {
        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        boxes.reserve(group.size());
        scores.reserve(group.size());
        for (const auto& candidate : group) {
            boxes.push_back(candidate.box);
            scores.push_back(candidate.score);
        }

        std::vector<int> selected;
        cv::dnn::NMSBoxes(boxes, scores, confidenceThreshold, nmsThreshold, selected);
        for (const int index : selected) {
            kept.push_back(group[index]);
        }
    }
    std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) {
        return a.score == b.score ? a.index < b.index : a.score > b.score;
    });

    std::vector<Detection> detections;
    for (const auto& candidate : kept) {
        const cv::Rect box = transform.restore(candidate.box);
        if (!box.empty()) {
            detections.push_back({candidate.classId, labels[candidate.classId], candidate.score, box});
        }
        if (classAware && detections.size() == 300) {
            break;
        }
    }
    return detections;
}

} // namespace yolov8::detail
