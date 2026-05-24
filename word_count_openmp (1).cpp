
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <sstream>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <omp.h>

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

static size_t safeSplit(const std::string& text, size_t pos) {
    if (pos >= text.size()) return text.size();
    while (pos < text.size() && text[pos] != ' ') pos++;
    return pos;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <total_words> <top_n> [num_threads]\n", argv[0]);
        return 1;
    }

    long long totalWords = atoll(argv[1]);
    int topN = atoi(argv[2]);
    int numThreads = (argc >= 4) ? atoi(argv[3]) : omp_get_max_threads();

    omp_set_num_threads(numThreads);

    auto t0 = std::chrono::high_resolution_clock::now();

    std::string text = generateText(totalWords, 42u);

    int actualThreads = numThreads;
    std::vector<std::unordered_map<std::string, long long>> localFreqs(numThreads);

    #pragma omp parallel num_threads(numThreads)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();

        if (tid == 0) actualThreads = nth;

        size_t total = text.size();
        size_t blockSize = total / nth;

        size_t start = safeSplit(text, (size_t)tid * blockSize);
        size_t end   = (tid == nth - 1) ? total : safeSplit(text, (size_t)(tid + 1) * blockSize);

        if (start < end) {
            std::string chunk = text.substr(start, end - start);
            localFreqs[tid] = countWords(chunk);
        }
    }

    std::unordered_map<std::string, long long> globalFreq;
    globalFreq.reserve(VOCAB_SIZE * 2);
    for (int t = 0; t < numThreads; t++) {
        for (auto it = localFreqs[t].begin(); it != localFreqs[t].end(); ++it)
            globalFreq[it->first] += it->second;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::vector<std::pair<long long, std::string>> sorted;
    sorted.reserve(globalFreq.size());
    for (auto it = globalFreq.begin(); it != globalFreq.end(); ++it)
        sorted.push_back(std::make_pair(it->second, it->first));
    std::sort(sorted.begin(), sorted.end(), std::greater<std::pair<long long, std::string>>());

    printf("Total words : %lld\n", totalWords);
    printf("Threads     : %d (OpenMP)\n", actualThreads);
    printf("Time        : %.4f sec\n\n", elapsed);
    printf("Top-%d words:\n", topN);
    for (int i = 0; i < topN && i < (int)sorted.size(); i++)
        printf("  %2d. %-12s %lld\n", i + 1,
            sorted[i].second.c_str(), sorted[i].first);

    return 0;
}
