#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>
#include "include/onnxruntime_c_api.h"

int main() {
    // Initialize ONNX Runtime
    const OrtApi* g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env;
    g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "test", &env);
    
    OrtSessionOptions* session_options;
    g_ort->CreateSessionOptions(&session_options);
    OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0);
    
    OrtSession* session;
    std::wstring model_path = L"best_model.quant.onnx";
    g_ort->CreateSession(env, (const ORTCHAR_T*)model_path.c_str(), session_options, &session);
    
    if (!session) {
        std::cout << "Failed to load model!" << std::endl;
        return 1;
    }
    
    // Read common contexts
    std::ifstream in("common_contexts.bin", std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        std::cout << "Failed to open common_contexts.bin!" << std::endl;
        return 1;
    }
    
    std::vector<std::pair<std::vector<int64_t>, int>> contexts;
    while (true) {
        uint8_t len;
        if (!in.read((char*)&len, 1)) break;
        std::vector<char> buf(len);
        in.read(buf.data(), len);
        int count;
        in.read((char*)&count, 4);
        
        std::vector<int64_t> ctx(len);
        for (int i = 0; i < len; i++) ctx[i] = (uint8_t)buf[i];
        
        contexts.push_back({ctx, count});
    }
    in.close();
    
    std::cout << "Loaded " << contexts.size() << " contexts." << std::endl;
    
    OrtMemoryInfo* memory_info;
    g_ort->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &memory_info);
    
    std::ofstream out("sparse_neural_table.bin", std::ios::out | std::ios::binary);
    
    std::cout << "Generating Sparse Neural Table..." << std::endl;
    
    for (size_t i = 0; i < contexts.size(); i++) {
        const auto& ctx = contexts[i].first;
        int64_t dims[] = {1, (int64_t)ctx.size()};
        
        OrtValue* input_tensor = nullptr;
        g_ort->CreateTensorWithDataAsOrtValue(memory_info, (void*)ctx.data(), ctx.size() * sizeof(int64_t), dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &input_tensor);
        
        const char* input_names[] = {"input"};
        const char* output_names[] = {"output"};
        OrtValue* output_tensor = nullptr;
        
        g_ort->Run(session, nullptr, input_names, &input_tensor, 1, output_names, 1, &output_tensor);
        
        float* output_data;
        g_ort->GetTensorMutableData(output_tensor, (void**)&output_data);
        
        // Output shape is [1, seq_len, 256]
        // We need the last position
        int last_pos = (ctx.size() - 1) * 256;
        
        float max_logit = -INFINITY;
        for (int j = 0; j < 256; j++) {
            if (output_data[last_pos + j] > max_logit) max_logit = output_data[last_pos + j];
        }
        
        std::vector<float> probs(256, 0.0f);
        float sum_exps = 0;
        for (int j = 0; j < 256; j++) {
            probs[j] = std::exp(output_data[last_pos + j] - max_logit);
            sum_exps += probs[j];
        }
        for (int j = 0; j < 256; j++) probs[j] /= sum_exps;
        
        // Write context length, context, and probabilities
        uint8_t len = ctx.size();
        out.write((char*)&len, 1);
        std::vector<uint8_t> buf(len);
        for (int j = 0; j < len; j++) buf[j] = ctx[j];
        out.write((char*)buf.data(), len);
        out.write((char*)probs.data(), 256 * sizeof(float));
        
        g_ort->ReleaseValue(input_tensor);
        g_ort->ReleaseValue(output_tensor);
        
        if (i % 1000 == 0) {
            std::cout << "Processed " << i << "/" << contexts.size() << " contexts..." << std::endl;
        }
    }
    
    out.close();
    g_ort->ReleaseMemoryInfo(memory_info);
    g_ort->ReleaseSession(session);
    g_ort->ReleaseSessionOptions(session_options);
    g_ort->ReleaseEnv(env);
    
    std::cout << "Sparse Neural Table saved!" << std::endl;
    return 0;
}
