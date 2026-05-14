#include <iostream>
#include <vector>
#include <fstream>
#include <map>
#include <string>
#include <algorithm>

int main() {
    std::vector<std::string> files = {"stb_image.h"};
    std::string text = "";
    
    for (const auto& file : files) {
        std::ifstream in(file, std::ios::in | std::ios::binary);
        if (in.is_open()) {
            std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            text += content;
            in.close();
        }
    }
    
    std::cout << "Total text size: " << text.size() << " bytes" << std::endl;
    
    std::map<std::string, int> counts;
    
    // Order 3
    for (size_t i = 0; i < text.size() - 3; i++) {
        counts[text.substr(i, 3)]++;
    }
    
    // Order 4
    for (size_t i = 0; i < text.size() - 4; i++) {
        counts[text.substr(i, 4)]++;
    }
    
    std::vector<std::pair<std::string, int>> vec(counts.begin(), counts.end());
    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    
    int num_to_take = std::min(10000, (int)vec.size());
    std::cout << "Taking top " << num_to_take << " contexts." << std::endl;
    
    std::ofstream out("common_contexts.bin", std::ios::out | std::ios::binary);
    for (int i = 0; i < num_to_take; i++) {
        uint8_t len = vec[i].first.size();
        out.write((char*)&len, 1);
        out.write(vec[i].first.data(), len);
        int count = vec[i].second;
        out.write((char*)&count, 4);
    }
    out.close();
    
    std::cout << "Saved to common_contexts.bin!" << std::endl;
    return 0;
}
