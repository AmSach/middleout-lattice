#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <map>
#include "rangecoder.h"

// NeuralModel class for sparse contexts
class NeuralSparseModel : public rangecoder::PModel {
    const float* probs;
    std::vector<rangecoder::range_t> intProbs;
    std::vector<rangecoder::range_t> cumfreq;
    int N;
public:
    NeuralSparseModel(const float* p, int n) : probs(p), N(n) {
        intProbs.resize(N);
        cumfreq.resize(N + 1, 0);
        
        rangecoder::range_t scale = 1000000;
        rangecoder::range_t sum = 0;
        
        for (int i = 0; i < N; i++) {
            intProbs[i] = std::round(probs[i] * scale);
            if (intProbs[i] == 0) intProbs[i] = 1; // Ensure non-zero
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

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: codec_ppm_neural <file_path>" << std::endl;
        return 1;
    }
    
    std::string file_path = argv[1];
    
    // Load Sparse Neural Table
    std::ifstream sparse_file("sparse_neural_table.bin", std::ios::in | std::ios::binary);
    if (!sparse_file.is_open()) {
        std::cout << "Failed to open sparse_neural_table.bin!" << std::endl;
        return 1;
    }
    
    std::map<std::string, std::vector<float>> sparse_table;
    while (true) {
        uint8_t len;
        if (!sparse_file.read((char*)&len, 1)) break;
        std::vector<char> buf(len);
        sparse_file.read(buf.data(), len);
        std::vector<float> probs(256);
        sparse_file.read((char*)probs.data(), 256 * sizeof(float));
        
        sparse_table[std::string(buf.begin(), buf.end())] = probs;
    }
    sparse_file.close();
    
    std::cout << "Loaded " << sparse_table.size() << " sparse contexts." << std::endl;
    
    // Load Order-2 Table for fallback
    std::ifstream table_file("neural_table.bin", std::ios::in | std::ios::binary);
    if (!table_file.is_open()) {
        std::cout << "Failed to open neural_table.bin!" << std::endl;
        return 1;
    }
    
    std::vector<float> order2_table(65536 * 256);
    table_file.read((char*)order2_table.data(), order2_table.size() * sizeof(float));
    table_file.close();
    
    std::cout << "Order-2 Table loaded!" << std::endl;
    
    std::ifstream instream(file_path, std::ios::in | std::ios::binary);
    if (!instream.is_open()) {
        std::cout << "Failed to open file!" << std::endl;
        return 1;
    }
    
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(instream)), std::istreambuf_iterator<char>());
    instream.close();
    
    std::cout << "Original Size: " << data.size() << " bytes" << std::endl;
    
    rangecoder::RangeEncoder encoder;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    for (size_t i = 0; i < data.size(); i++) {
        bool found = false;
        std::vector<float> probs(256, 1.0f / 256.0f); // Fallback uniform
        
        // Try Order 4
        if (i >= 4) {
            std::string ctx(data.begin() + i - 4, data.begin() + i);
            if (sparse_table.find(ctx) != sparse_table.end()) {
                probs = sparse_table[ctx];
                found = true;
            }
        }
        
        // Try Order 3
        if (!found && i >= 3) {
            std::string ctx(data.begin() + i - 3, data.begin() + i);
            if (sparse_table.find(ctx) != sparse_table.end()) {
                probs = sparse_table[ctx];
                found = true;
            }
        }
        
        // Try Order 2 (Fallback to full table)
        if (!found) {
            int byte1 = (i > 1) ? data[i - 2] : 0;
            int byte2 = (i > 0) ? data[i - 1] : 0;
            int pair_idx = (byte1 << 8) | byte2;
            probs = std::vector<float>(order2_table.begin() + pair_idx * 256, order2_table.begin() + (pair_idx + 1) * 256);
        }
        
        NeuralSparseModel model(probs.data(), 256);
        encoder.encode(model, data[i]);
    }
    
    std::vector<uint8_t> comp = encoder.finish();
    std::ofstream outf("compressed_ppm.rc", std::ios::out | std::ios::binary);
    outf.write((char*)comp.data(), comp.size());
    outf.close();
    
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end_time - start_time;
    
    std::cout << "Compressed in " << diff.count() << " seconds." << std::endl;
    std::cout << "Compressed Size: " << comp.size() << " bytes" << std::endl;
    
    return 0;
}
