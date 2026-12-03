#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include "ObjectDetection.h"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <onnxruntime_cxx_api.h>

namespace py = pybind11;

const std::vector<int> targetClasses = {0, 1, 2, 3, 4, 5, 6, 7};

ObjectDetector::ObjectDetector()
    : env_(ORT_LOGGING_LEVEL_WARNING, "AgenticVisionSystem")
{
}

Ort::Session& ObjectDetector::loadModel(const std::string& modelName)
{
    try
    {
        const std::filesystem::path modelPath =
            std::filesystem::current_path() / "models" / modelName;
        if (!std::filesystem::is_regular_file(modelPath))
        {
            throw std::runtime_error("ONNX model not found: " + modelPath.string());
        }

        Ort::SessionOptions options;
        session_ = std::make_unique<Ort::Session>(
            env_, modelPath.string().c_str(), options);
        return *session_;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Failed to load ONNX model '" << modelName
                  << "': " << error.what() << '\n';
        throw;
    }
}

