#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <sstream>
#include <cstdlib>
#include <cstdio>
#include <chrono>

static const char* VOCAB[] = {
    "the","be","to","of","and","a","in","that","have","it",
    "for","not","on","with","he","as","you","do","at","this",
    "but","his","by","from","they","we","say","her","she","or",
    "an","will","my","one","all","would","there","their","what","so",
    "up","out","if","about","who","get","which","go","me","when",
    "make","can","like","time","no","just","him","know","take","people",
    "into","year","your","good","some","could","them","see","other","than",
    "then","now","look","only","come","its","over","think","also","back",
    "after","use","two","how","our","work","first","well","way","even",
    "new","want","because","any","these","give","day","most","us","great"
};
static const int VOCAB_SIZE = 100;

static std::string generateText(long long count, unsigned seed) {
    std::string text;
    text.reserve((size_t)count * 6);
    unsigned state = seed;
    for (long long i = 0; i < count; i++) {
        state = state * 1664525u + 1013904223u;
        int idx = (int)((state >> 16) % VOCAB_SIZE);
        if (i > 0) text += ' ';
        text += VOCAB[idx];
    }
    return text;
}

static std::unordered_map<std::string, long long>
countWords(const std::string& text) {
    std::unordered_map<std::string, long long> freq;
    freq.reserve(VOCAB_SIZE * 2);
    std::istringstream ss(text);
    std::string word;
    while (ss >> word) freq[word]++;
    return freq;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <total_words> <top_n>\n", argv[0]);
        return 1;
    }

    long long totalWords = atoll(argv[1]);
    int topN = atoi(argv[2]);

    auto t0 = std::chrono::high_resolution_clock::now();

    std::string text = generateText(totalWords, 42u);

    std::unordered_map<std::string, long long> freq = countWords(text);

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::vector<std::pair<long long, std::string>> sorted;
    sorted.reserve(freq.size());
    for (auto it = freq.begin(); it != freq.end(); ++it)
        sorted.push_back(std::make_pair(it->second, it->first));
    std::sort(sorted.begin(), sorted.end(), std::greater<std::pair<long long, std::string>>());

    printf("Total words : %lld\n", totalWords);
    printf("Threads     : 1 (serial)\n");
    printf("Time        : %.4f sec\n\n", elapsed);
    printf("Top-%d words:\n", topN);
    for (int i = 0; i < topN && i < (int)sorted.size(); i++)
        printf("  %2d. %-12s %lld\n", i + 1,
            sorted[i].second.c_str(), sorted[i].first);

    return 0;
}
