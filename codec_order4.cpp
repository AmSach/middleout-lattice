#include <iostream>
#include <vector>
#include <fstream>
#include <map>
#include <string>
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <tuple>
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

// LZ77 search in C++
std::pair<int, int> find_longest_match(const std::vector<int>& stream, int pos, int max_window = 1024) {
    int best_offset = 0;
    int best_len = 0;
    int limit = std::min(255, (int)stream.size() - pos);
    if (limit < 3) return {0, 0};
    
    int start = std::max(0, pos - max_window);
    for (int i = start; i < pos; i++) {
        int len = 0;
        while (len < limit && stream[i + len] == stream[pos + len]) {
            len++;
        }
        if (len > best_len) {
            best_len = len;
            best_offset = pos - i;
        }
    }
    if (best_len >= 3) return {best_offset, best_len};
    return {0, 0};
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: codec_order4 <file_path>" << std::endl;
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
    repair_compress(data, stream, rules, 1024);
    int vocab_size = 256 + rules.size();
    
    // Order-4 Counts
    std::map<std::tuple<int, int, int, int>, std::vector<int>> counts;
    std::map<std::tuple<int, int, int, int>, int> totals;
    
    // Order-3 Fallback Counts
    std::map<std::tuple<int, int, int>, std::vector<int>> counts_o3;
    std::map<std::tuple<int, int, int>, int> totals_o3;
    
    // Order-2 Fallback Counts
    std::map<std::pair<int, int>, std::vector<int>> counts_o2;
    std::map<std::pair<int, int>, int> totals_o2;

    class DynamicModel : public rangecoder::PModel {
        const std::vector<int>& row;
        int total;
        int N;
    public:
        DynamicModel(const std::vector<int>& r, int t) : row(r), total(t), N(r.size()) {}
        rangecoder::range_t c_freq(int index) const override { return row[index]; }
        rangecoder::range_t cum_freq(int index) const override {
            rangecoder::range_t cum = 0;
            for (int i = 0; i < index; i++) cum += row[i];
            return cum;
        }
        int min_index() const override { return 0; }
        int max_index() const override { return N - 1; }
    };

    rangecoder::RangeEncoder encoder;
    std::vector<int> match_counts(2, 1);
    int match_total = 2;
    std::vector<int> len_counts(256, 1);
    int len_total = 256;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    int pos = 0;
    while (pos < stream.size()) {
        auto [offset, length] = find_longest_match(stream, pos);
        
        // Contexts
        int s1 = pos > 3 ? stream[pos - 4] : 0;
        int s2 = pos > 2 ? stream[pos - 3] : 0;
        int s3 = pos > 1 ? stream[pos - 2] : 0;
        int s4 = pos > 0 ? stream[pos - 1] : 0;
        
        auto key4 = std::make_tuple(s1, s2, s3, s4);
        auto key3 = std::make_tuple(s2, s3, s4);
        auto key2 = std::make_pair(s3, s4);
        
        const std::vector<int>* p_row = nullptr;
        int total = 0;
        
        if (counts.find(key4) != counts.end()) { p_row = &counts[key4]; total = totals[key4]; }
        else if (counts_o3.find(key3) != counts_o3.end()) { p_row = &counts_o3[key3]; total = totals_o3[key3]; }
        else if (counts_o2.find(key2) != counts_o2.end()) { p_row = &counts_o2[key2]; total = totals_o2[key2]; }
        else { static std::vector<int> uniform(vocab_size, 1); p_row = &uniform; total = vocab_size; }
        
        if (length >= 3) {
            // Encode match flag
            DynamicModel match_model(match_counts, match_total);
            encoder.encode(match_model, 1);
            match_counts[1]++; match_total++;
            
            // Encode length
            DynamicModel len_model(len_counts, len_total);
            encoder.encode(len_model, length - 3);
            len_counts[length - 3]++; len_total++;
            
            // Encode offset
            encoder.encode(len_model, offset >> 8);
            len_counts[offset >> 8]++; len_total++;
            
            encoder.encode(len_model, offset & 0xFF);
            len_counts[offset & 0xFF]++; len_total++;
            
            // Update counts for matched symbols
            for (int i = 0; i < length; i++) {
                int c1 = (pos + i > 3) ? stream[pos + i - 4] : 0;
                int c2 = (pos + i > 2) ? stream[pos + i - 3] : 0;
                int c3 = (pos + i > 1) ? stream[pos + i - 2] : 0;
                int c4 = (pos + i > 0) ? stream[pos + i - 1] : 0;
                int curr = stream[pos + i];
                
                auto k4 = std::make_tuple(c1, c2, c3, c4);
                auto k3 = std::make_tuple(c2, c3, c4);
                auto k2 = std::make_pair(c3, c4);
                
                if (counts.find(k4) == counts.end()) { counts[k4] = std::vector<int>(vocab_size, 1); totals[k4] = vocab_size; }
                counts[k4][curr]++; totals[k4]++;
                
                if (counts_o3.find(k3) == counts_o3.end()) { counts_o3[k3] = std::vector<int>(vocab_size, 1); totals_o3[k3] = vocab_size; }
                counts_o3[k3][curr]++; totals_o3[k3]++;
                
                if (counts_o2.find(k2) == counts_o2.end()) { counts_o2[k2] = std::vector<int>(vocab_size, 1); totals_o2[k2] = vocab_size; }
                counts_o2[k2][curr]++; totals_o2[k2]++;
            }
            pos += length;
        } else {
            // Encode literal flag
            DynamicModel match_model(match_counts, match_total);
            encoder.encode(match_model, 0);
            match_counts[0]++; match_total++;
            
            int curr = stream[pos];
            
            DynamicModel model(*p_row, total);
            encoder.encode(model, curr);
            
            // Update counts
            auto k4 = std::make_tuple(s1, s2, s3, s4);
            auto k3 = std::make_tuple(s2, s3, s4);
            auto k2 = std::make_pair(s3, s4);
            
            if (counts.find(k4) == counts.end()) { counts[k4] = std::vector<int>(vocab_size, 1); totals[k4] = vocab_size; }
            counts[k4][curr]++; totals[k4]++;
            
            if (counts_o3.find(k3) == counts_o3.end()) { counts_o3[k3] = std::vector<int>(vocab_size, 1); totals_o3[k3] = vocab_size; }
            counts_o3[k3][curr]++; totals_o3[k3]++;
            
            if (counts_o2.find(k2) == counts_o2.end()) { counts_o2[k2] = std::vector<int>(vocab_size, 1); totals_o2[k2] = vocab_size; }
            counts_o2[k2][curr]++; totals_o2[k2]++;
            
            pos++;
        }
    }
    
    std::vector<uint8_t> comp = encoder.finish();
    std::ofstream outf("compressed_order4.rc", std::ios::out | std::ios::binary);
    outf.write((char*)comp.data(), comp.size());
    outf.close();
    
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end_time - start_time;
    
    std::cout << "Compressed in " << diff.count() << " seconds." << std::endl;
    std::cout << "Compressed Size: " << comp.size() << " bytes" << std::endl;
    
    return 0;
}
