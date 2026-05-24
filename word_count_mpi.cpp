#include <mpi.h>
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <cstdio>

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
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == 0)
            fprintf(stderr, "Usage: mpiexec -n <P> %s <total_words> <top_n>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    long long totalWords = atoll(argv[1]);
    int topN = atoi(argv[2]);

    double start = MPI_Wtime();

    long long block = totalWords / size;
    long long remainder = totalWords % size;
    long long myCount = block + (rank < remainder ? 1 : 0);

    std::string localText = generateText(myCount, (unsigned)(rank * 1234567 + 42));

    std::unordered_map<std::string, long long> localFreq = countWords(localText);

    std::string serialized;
    for (auto it = localFreq.begin(); it != localFreq.end(); ++it) {
        char buf[32];
        sprintf_s(buf, sizeof(buf), "%lld", it->second);
        serialized += it->first + ":" + buf + " ";
    }

    int localSize = (int)serialized.size();
    std::vector<int> allSizes(size);
    MPI_Gather(&localSize, 1, MPI_INT,
        allSizes.data(), 1, MPI_INT,
        0, MPI_COMM_WORLD);

    std::vector<int> displs(size, 0);
    int totalSize = 0;
    if (rank == 0) {
        for (int i = 0; i < size; i++) {
            displs[i] = totalSize;
            totalSize += allSizes[i];
        }
    }

    std::vector<char> recvBuf(rank == 0 ? totalSize : 1);
    MPI_Gatherv(serialized.data(), localSize, MPI_CHAR,
        recvBuf.data(), allSizes.data(), displs.data(), MPI_CHAR,
        0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::unordered_map<std::string, long long> globalFreq;
        globalFreq.reserve(VOCAB_SIZE * 2);

        std::istringstream ss(std::string(recvBuf.begin(), recvBuf.end()));
        std::string token;
        while (ss >> token) {
            size_t sep = token.find(':');
            if (sep == std::string::npos) continue;
            std::string word = token.substr(0, sep);
            long long   cnt  = atoll(token.substr(sep + 1).c_str());
            globalFreq[word] += cnt;
        }

        double elapsed = MPI_Wtime() - start;

        std::vector<std::pair<long long, std::string>> sorted;
        sorted.reserve(globalFreq.size());
        for (auto it = globalFreq.begin(); it != globalFreq.end(); ++it) {
            sorted.push_back(std::make_pair(it->second, it->first));
        }
        std::sort(sorted.begin(), sorted.end(), std::greater<std::pair<long long, std::string>>());

        printf("Total words : %lld\n", totalWords);
        printf("Processes   : %d\n", size);
        printf("Time        : %.4f sec\n\n", elapsed);
        printf("Top-%d words:\n", topN);
        for (int i = 0; i < topN && i < (int)sorted.size(); i++)
            printf("  %2d. %-12s %lld\n", i + 1,
                sorted[i].second.c_str(), sorted[i].first);
    }

    MPI_Finalize();
    return 0;
}
