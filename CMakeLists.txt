cmake_minimum_required(VERSION 3.20)
project(YOLOv8CppWrapper LANGUAGES CXX)

option(YOLOV8_WITH_TORCHSCRIPT "Build the LibTorch backend" OFF)

find_package(OpenCV 4.8 REQUIRED COMPONENTS core imgproc imgcodecs dnn)

add_library(yolov8 STATIC src/YoloV8.cpp src/Pipeline.cpp)
add_library(yolov8::yolov8 ALIAS yolov8)
target_compile_features(yolov8 PUBLIC cxx_std_17)
target_include_directories(yolov8 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(yolov8 PUBLIC opencv_core PRIVATE opencv_dnn opencv_imgproc)

if(YOLOV8_WITH_TORCHSCRIPT)
    find_package(Torch CONFIG REQUIRED)
    target_compile_definitions(yolov8 PRIVATE YOLOV8_WITH_TORCHSCRIPT)
    target_link_libraries(yolov8 PRIVATE ${TORCH_LIBRARIES})
endif()

add_executable(yolov8_detect examples/main.cpp)
target_link_libraries(yolov8_detect PRIVATE yolov8::yolov8 opencv_imgcodecs)

include(CTest)
if(BUILD_TESTING)
    add_executable(yolov8_pipeline_tests tests/PipelineTests.cpp)
    target_include_directories(yolov8_pipeline_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(yolov8_pipeline_tests PRIVATE yolov8::yolov8)
    add_test(NAME pipeline COMMAND yolov8_pipeline_tests)
    add_test(NAME cli_help COMMAND yolov8_detect --help)
endif()
