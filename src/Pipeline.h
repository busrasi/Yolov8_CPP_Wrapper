#pragma once

#include "yolov8/YoloV8.h"

namespace yolov8::detail {

struct ImageTransform {
    cv::Size originalSize;
    double scaleX;
    double scaleY;
    int left;
    int top;

    cv::Rect restore(const cv::Rect2d& box) const;
};

struct PreparedInput {
    cv::Mat blob;
    ImageTransform transform;
};

PreparedInput preprocess(const cv::Mat& image, int inputSize, ModelFormat format);
void validateInputBlob(const cv::Mat& blob, int inputSize);

std::vector<Detection> postprocess(const cv::Mat& predictions, const ImageTransform& transform,
                                   const std::vector<std::string>& labels, float confidenceThreshold,
                                   float nmsThreshold, ModelFormat format);

} // namespace yolov8::detail
