#include "ObjectDetection.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
// Minimal ONNX Identity graph with a float[1] input and output.
constexpr unsigned char modelFixture[] = {
    0x08, 0x09, 0x3a, 0x52, 0x0a, 0x19, 0x0a, 0x05, 0x69, 0x6e, 0x70, 0x75,
    0x74, 0x12, 0x06, 0x6f, 0x75, 0x74, 0x70, 0x75, 0x74, 0x22, 0x08, 0x49,
    0x64, 0x65, 0x6e, 0x74, 0x69, 0x74, 0x79, 0x12, 0x0a, 0x74, 0x65, 0x73,
    0x74, 0x5f, 0x67, 0x72, 0x61, 0x70, 0x68, 0x5a, 0x13, 0x0a, 0x05, 0x69,
    0x6e, 0x70, 0x75, 0x74, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12, 0x04,
    0x0a, 0x02, 0x08, 0x01, 0x62, 0x14, 0x0a, 0x06, 0x6f, 0x75, 0x74, 0x70,
    0x75, 0x74, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0a, 0x02,
    0x08, 0x01, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x11};

class TemporaryWorkingDirectory
{
public:
    TemporaryWorkingDirectory()
        : originalPath_(std::filesystem::current_path()),
          testPath_(std::filesystem::temp_directory_path() /
                    ("object-detector-tests-" +
                     std::to_string(std::chrono::steady_clock::now()
                                        .time_since_epoch()
                                        .count())))
    {
        std::filesystem::create_directories(testPath_ / "models");
        std::filesystem::current_path(testPath_);
    }

    ~TemporaryWorkingDirectory()
    {
        std::error_code error;
        std::filesystem::current_path(originalPath_, error);
        std::filesystem::remove_all(testPath_, error);
    }

private:
    std::filesystem::path originalPath_;
    std::filesystem::path testPath_;
};

void writeModelFixture(const std::string& name)
{
    std::ofstream modelFile(
        std::filesystem::current_path() / "models" / name,
        std::ios::binary);
    modelFile.write(
        reinterpret_cast<const char*>(modelFixture), sizeof(modelFixture));
    if (!modelFile)
    {
        throw std::runtime_error("Could not write ONNX test fixture");
    }
}

void testLoadsModelByName()
{
    TemporaryWorkingDirectory workingDirectory;
    writeModelFixture("tiny-test-model.onnx");

    ObjectDetector detector;
    Ort::Session& session = detector.loadModel("tiny-test-model.onnx");
    if (session.GetInputCount() != 1)
    {
        throw std::runtime_error("Loaded model should have one input");
    }
}

void testMissingModelThrows()
{
    TemporaryWorkingDirectory workingDirectory;
    ObjectDetector detector;

    try
    {
        detector.loadModel("missing.onnx");
    }
    catch (const std::runtime_error& error)
    {
        if (std::string(error.what()).find("ONNX model not found") !=
            std::string::npos)
        {
            return;
        }
        throw;
    }

    throw std::runtime_error("Loading a missing model should throw");
}

void testInvalidModelThrows()
{
    TemporaryWorkingDirectory workingDirectory;
    {
        std::ofstream invalidModel(
            std::filesystem::current_path() / "models" / "invalid.onnx",
            std::ios::binary);
        invalidModel << "not an ONNX model";
    }

    ObjectDetector detector;
    try
    {
        detector.loadModel("invalid.onnx");
    }
    catch (const std::exception&)
    {
        return;
    }

    throw std::runtime_error("Loading an invalid model should throw");
}
}

int main()
{
    try
    {
        testLoadsModelByName();
        testMissingModelThrows();
        testInvalidModelThrows();
        std::cout << "All ObjectDetector tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ObjectDetector test failed: " << error.what() << '\n';
        return 1;
    }
}
