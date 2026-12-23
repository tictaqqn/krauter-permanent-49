// ref_perm.cpp -- definition-level reference permanent for +-1 matrices (test oracle only).
//
// Reads one or more matrices: each is a run of consecutive lines made of '+'/'-' only (any other line,
// including an empty one, separates matrices). Prints one line per matrix: the permanent as a decimal integer.
//
//   default   Ryser's inclusion-exclusion formula on the full n x n matrix,
//             per(A) = (-1)^n sum_{S != {}} (-1)^|S| prod_i sum_{j in S} a_ij,
//             with wrapping 128-bit arithmetic: exact for n <= 33 because |per(A)| <= n! < 2^127.
//   --expand  expansion over all n! permutations (the definition itself), n <= 12.
//   --threads T  (Ryser only; T is rounded down to a power of two)
//
// Build: g++ -O2 -fopenmp -std=c++17 -o ref_perm ref_perm.cpp
#include <omp.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

typedef unsigned __int128 u128;
typedef __int128 i128;
typedef std::vector<std::vector<int>> Mat;

static std::string dec(i128 v) {
    if (v == 0) return "0";
    bool neg = v < 0;
    u128 u = neg ? (u128)0 - (u128)v : (u128)v;
    std::string s;
    while (u) {
        s.push_back((char)('0' + (int)(u % 10)));
        u /= 10;
    }
    if (neg) s.push_back('-');
    return std::string(s.rbegin(), s.rend());
}

static i128 expand(const Mat& a, int row, unsigned used) {
    const int n = (int)a.size();
    if (row == n) return 1;
    i128 tot = 0;
    for (int j = 0; j < n; ++j)
        if (!((used >> j) & 1)) {
            i128 sub = expand(a, row + 1, used | (1u << j));
            tot += a[row][j] > 0 ? sub : -sub;
        }
    return tot;
}

static i128 ryser(const Mat& a, int threads) {
    const int n = (int)a.size();
    int tb = 0;
    while ((2 << tb) <= threads && tb + 1 < n) ++tb; // top tb columns are fixed per thread
    const int low = n - tb;
    std::vector<u128> part((size_t)1 << tb, 0);
#pragma omp parallel for num_threads(1 << tb) schedule(static, 1)
    for (int th = 0; th < (1 << tb); ++th) {
        std::vector<long long> r(n, 0);
        int cnt = 0; // |S|
        for (int b = 0; b < tb; ++b)
            if ((th >> b) & 1) {
                for (int i = 0; i < n; ++i) r[i] += a[i][low + b];
                ++cnt;
            }
        u128 tot = 0;
        auto addterm = [&]() {
            u128 prod = 1;
            for (int i = 0; i < n; ++i) prod *= (u128)(i128)r[i];
            if (cnt & 1)
                tot -= prod;
            else
                tot += prod;
        };
        if (cnt > 0) addterm(); // lower part empty
        const uint64_t lim = (uint64_t)1 << low;
        for (uint64_t g = 1; g < lim; ++g) { // Gray code over the lower columns
            const int j = __builtin_ctzll(g);
            const uint64_t gray = g ^ (g >> 1);
            if ((gray >> j) & 1) {
                for (int i = 0; i < n; ++i) r[i] += a[i][j];
                ++cnt;
            } else {
                for (int i = 0; i < n; ++i) r[i] -= a[i][j];
                --cnt;
            }
            addterm();
        }
        part[th] = tot;
    }
    u128 tot = 0;
    for (u128 v : part) tot += v;
    if (n & 1) tot = (u128)0 - tot;
    return (i128)tot;
}

int main(int argc, char** argv) {
    bool use_expand = false;
    int threads = 1;
    const char* path = nullptr;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--expand")
            use_expand = true;
        else if (s == "--threads" && i + 1 < argc)
            threads = atoi(argv[++i]);
        else
            path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage: ref_perm [--expand] [--threads T] matrices.txt\n");
        return 2;
    }
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    std::vector<Mat> mats;
    Mat cur;
    std::string line;
    auto flush = [&]() {
        if (!cur.empty()) mats.push_back(cur);
        cur.clear();
    };
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        bool ok = !line.empty();
        for (char c : line)
            if (c != '+' && c != '-') ok = false;
        if (!ok) {
            flush();
            continue;
        }
        std::vector<int> row;
        for (char c : line) row.push_back(c == '+' ? 1 : -1);
        cur.push_back(row);
    }
    flush();
    for (const Mat& a : mats) {
        const int n = (int)a.size();
        for (auto& r : a)
            if ((int)r.size() != n) {
                fprintf(stderr, "matrix is not square\n");
                return 2;
            }
        if (use_expand ? n > 12 : n > 33) {
            fprintf(stderr, "n = %d too large for this method\n", n);
            return 2;
        }
        i128 v = use_expand ? expand(a, 0, 0) : ryser(a, threads);
        printf("%s\n", dec(v).c_str());
    }
    return 0;
}
