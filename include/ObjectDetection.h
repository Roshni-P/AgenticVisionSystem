#pragma once

#include <memory>
#include <string>
#include <onnxruntime_cxx_api.h>

class ObjectDetector
{
public:
    ObjectDetector();
    Ort::Session& loadModel(const std::string& modelName);

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
};
