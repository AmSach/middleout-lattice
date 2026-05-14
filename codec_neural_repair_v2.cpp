#include <iostream>
#include <vector>
#include <fstream>
#include <map>
#include <string>
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>
#include "include/onnxruntime_c_api.h"
#include "rangecoder.h"

// Simple Re-Pair implementation in C++
void repair_compress(const std::vector<uint8_t>& data, std::vector<int>& stream, std::map<int, std::pair<int, int>>& rules, int max_rules = 1024) {
    stream.clear();
    for (uint8_t b : data) stream.push_back(b);
    
    int next_symbol = 256;
    
    while (true) {
        std::map<std::pair<int, int>, int> pairs;
        for (size_t i = 0; i < stream.size() - 1; i++) {
            pairs[{stream[i], stream[i+1]}]++;
        }
        
        if (pairs.empty()) break;
        
        std::pair<int, int> best_pair;
        int best_count = 0;
        for (auto const& [pair, count] : pairs) {
            if (count > best_count) {
                best_count = count;
                best_pair = pair;
            }
        }
        
        if (best_count <= 2 || next_symbol >= 256 + max_rules) break;
        
        rules[next_symbol] = best_pair;
        
        std::vector<int> new_stream;
        for (size_t i = 0; i < stream.size(); i++) {
            if (i < stream.size() - 1 && stream[i] == best_pair.first && stream[i+1] == best_pair.second) {
                new_stream.push_back(next_symbol);
                i++;
            } else {
                new_stream.push_back(stream[i]);
            }
        }
        stream = new_stream;
        next_symbol++;
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: codec_neural_repair_v2 <file_path>" << std::endl;
        return 1;
    }
    
    std::string file_path = argv[1];
    
    std::ifstream instream(file_path, std::ios::in | std::ios::binary);
    if (!instream.is_open()) {
        std::cout << "Failed to open file!" << std::endl;
        return 1;
    }
    
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(instream)), std::istreambuf_iterator<char>());
    instream.close();
    
    std::cout << "Original Size: " << data.size() << " bytes" << std::endl;
    
    std::vector<int> stream;
    std::map<int, std::pair<int, int>> rules;
    
    std::cout << "Running Re-Pair..." << std::endl;
    repair_compress(data, stream, rules, 1024); // Use 1024 rules
    
    std::cout << "Re-Pair Stream Size: " << stream.size() << " symbols" << std::endl;
    int vocab_size = 1280; // Model vocab size
    
    // Find top pairs in the stream to query the model
    std::map<std::pair<int, int>, int> pair_counts;
    for (size_t i = 0; i < stream.size() - 1; i++) {
        pair_counts[{stream[i], stream[i+1]}]++;
    }
    
    std::vector<std::pair<std::pair<int, int>, int>> sorted_pairs(pair_counts.begin(), pair_counts.end());
    std::sort(sorted_pairs.begin(), sorted_pairs.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    
    int num_queries = std::min(1000, (int)sorted_pairs.size());
    std::cout << "Querying model for top " << num_queries << " pairs." << std::endl;
    
    // Initialize ONNX Runtime
    const OrtApi* g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env;
    g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "test", &env);
    
    OrtSessionOptions* session_options;
    g_ort->CreateSessionOptions(&session_options);
    OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0);
    
    OrtSession* session;
    std::wstring model_path = L"trained_model.onnx";
    g_ort->CreateSession(env, (const ORTCHAR_T*)model_path.c_str(), session_options, &session);
    
    if (!session) {
        std::cout << "Failed to load model!" << std::endl;
        return 1;
    }
    
    OrtMemoryInfo* memory_info;
    g_ort->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &memory_info);
    
    std::map<std::pair<int, int>, std::vector<float>> neural_probs;
    
    std::cout << "Running inference..." << std::endl;
    for (int i = 0; i < num_queries; i++) {
        int sym1 = sorted_pairs[i].first.first;
        int sym2 = sorted_pairs[i].first.second;
        
        std::vector<int64_t> padded_input(256, 0); // Pad with zeros
        padded_input[254] = sym1;
        padded_input[255] = sym2;
        
        int64_t dims[] = {1, 256}; // Always length 256
        
        OrtValue* input_tensor = nullptr;
        g_ort->CreateTensorWithDataAsOrtValue(memory_info, padded_input.data(), 256 * sizeof(int64_t), dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &input_tensor);
        
        const char* input_names[] = {"input"};
        const char* output_names[] = {"output"};
        OrtValue* output_tensor = nullptr;
        
        g_ort->Run(session, nullptr, input_names, &input_tensor, 1, output_names, 1, &output_tensor);
        
        float* output_data;
        g_ort->GetTensorMutableData(output_tensor, (void**)&output_data);
        
        int last_pos = 0; // Output shape is [1, 1280]
        float max_logit = -INFINITY;
        for (int j = 0; j < vocab_size; j++) {
            if (output_data[last_pos + j] > max_logit) max_logit = output_data[last_pos + j];
        }
        
        std::vector<float> probs(vocab_size, 0.0f);
        float sum_exps = 0;
        for (int j = 0; j < vocab_size; j++) {
            probs[j] = std::exp(output_data[last_pos + j] - max_logit);
            sum_exps += probs[j];
        }
        for (int j = 0; j < vocab_size; j++) probs[j] /= sum_exps;
        
        neural_probs[sorted_pairs[i].first] = probs;
        
        g_ort->ReleaseValue(input_tensor);
        g_ort->ReleaseValue(output_tensor);
    }
    
    std::cout << "Inference done! Compressing..." << std::endl;
    
    // Fallback to uniform for symbols without neural prediction
    std::vector<float> uniform_probs(vocab_size, 1.0f / vocab_size);
    
    class TableModel : public rangecoder::PModel {
        const float* probs;
        std::vector<rangecoder::range_t> intProbs;
        std::vector<rangecoder::range_t> cumfreq;
        int N;
    public:
        TableModel(const float* p, int n) : probs(p), N(n) {
            intProbs.resize(N);
            cumfreq.resize(N + 1, 0);
            rangecoder::range_t scale = 1000000;
            rangecoder::range_t sum = 0;
            for (int i = 0; i < N; i++) {
                intProbs[i] = std::round(probs[i] * scale);
                if (intProbs[i] == 0) intProbs[i] = 1;
                sum += intProbs[i];
            }
            if (sum != scale) {
                int diff = scale - sum;
                int maxIdx = 0;
                for (int i = 1; i < N; i++) {
                    if (intProbs[i] > intProbs[maxIdx]) maxIdx = i;
                }
                intProbs[maxIdx] += diff;
            }
            for (int i = 0; i < N; i++) {
                cumfreq[i + 1] = cumfreq[i] + intProbs[i];
            }
        }
        rangecoder::range_t c_freq(int index) const override { return intProbs[index]; }
        rangecoder::range_t cum_freq(int index) const override { return cumfreq[index]; }
        int min_index() const override { return 0; }
        int max_index() const override { return N - 1; }
    };
    
    rangecoder::RangeEncoder encoder;
    
    for (size_t i = 0; i < stream.size(); i++) {
        int sym = stream[i];
        const float* p = uniform_probs.data();
        
        if (sym >= vocab_size) {
            std::cout << "Error: symbol " << sym << " exceeds vocab_size " << vocab_size << " at pos " << i << std::endl;
            return 1;
        }
        
        if (i >= 2) {
            auto key = std::make_pair(stream[i-2], stream[i-1]);
            if (neural_probs.find(key) != neural_probs.end()) {
                p = neural_probs[key].data();
            }
        }
        
        TableModel model(p, vocab_size);
        encoder.encode(model, sym);
    }
    
    std::vector<uint8_t> comp = encoder.finish();
    std::ofstream outf("compressed_neural_repair_v2.rc", std::ios::out | std::ios::binary);
    outf.write((char*)comp.data(), comp.size());
    outf.close();
    
    std::cout << "Compressed Size: " << comp.size() << " bytes" << std::endl;
    
    g_ort->ReleaseMemoryInfo(memory_info);
    g_ort->ReleaseSession(session);
    g_ort->ReleaseSessionOptions(session_options);
    g_ort->ReleaseEnv(env);
    
    return 0;
}
