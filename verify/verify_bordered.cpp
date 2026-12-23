// verify_bordered.cpp
//
// Independent exact verifier for "bordered" +-1 matrices (Kraeuter's conjecture, Minc #36).
//
//   A = [[ M , eta ], [ eps , x ]]   n x n, entries +-1, N = n-1 even,
//   M (N x N) consists of d row "types", each occurring exactly twice, and s single rows (s even, s >= 2).
//
// The program detects that structure itself, evaluates
//
//   per(M)  = 2 * sum_{z,e} W(z,e) *        prod_l      c_l(z,e)
//   v_j     =     sum_{z,e} W(z,e) * g(z,e) prod_{l!=j} c_l(z,e)        (j = 1..N)
//   per(A)  = x * per(M) + sum_j eps_j * v_j
//
// in ONE pass over z in {-1,0,1}^d, e in {+-1}^s (e of the first single row fixed to +1), where
//
//   c_l(z,e) = sum_t z_t R_t[l] + (1/2) sum_i e_i S_i[l]
//   W(z,e)   = (prod_i e_i) * prod_t w(z_t),   w(+-1) = 1, w(0) = -2
//   g(z,e)   = sum_{single i} eta_i e_i + sum_{type t} (eta_t + eta_t') z_t
//
// (Glynn's formula with doubled rows; v_j = sum_i eta_i * per(M minus row i, column j).)
// A term with >= 2 zeros among c_1..c_N contributes nothing, a term with exactly one zero c_j0 = 0
// contributes only to v_j0, and only zero-free terms contribute to per(M).
//
// All sums are accumulated modulo 2^64 and modulo three primes just below 2^61. Because |per(A)| <= n!
// and 2^64*p1*p2*p3 > 2*(n! + 2^e(n)), "per(A) = +-2^e(n)" holds iff all four residues agree.
//
// How one term is evaluated (see README.md for the bounds):
//   * the d types are split into "outer" and k "inner" ones; for a fixed outer state the column vector is
//     c = h + tab[x], x in [0,3^k), all stored as int8 (|c_l| <= d + s/2 = N/2);
//   * precomputed bitsets "inner states x with tab[x][l] = a" are combined into "at least one zero column" and
//     "at least two zero columns"; only the states with at most one zero are touched individually;
//   * for a survivor, |c_l| are multiplied 8 at a time with AVX2 (16-, 32-, 64-bit products), two such lanes
//     form a "chunk" product < 2^55.1, and the chunks are multiplied modulo p = 2^61 - delta by folding the
//     high part of the 128-bit product (2^61 = delta mod p); modulo 2^64 the chunks are simply multiplied;
//   * a one-zero term is added to the accumulator of its column; a zero-free term adds U = W*g*prod c to the
//     table entry (column j, value c_j) of every column, and v_j = sum_a (table[j][a] / a) at the end.
//
// Build:  g++ -O3 -march=native -fopenmp -std=c++17 -o verify_bordered verify_bordered.cpp
// (needs AVX2 and a 64-bit target with unsigned __int128)

#include <immintrin.h>
#include <omp.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wignored-attributes" // __m256i as a template argument is fine here

typedef uint64_t u64;
typedef unsigned __int128 u128;

// ---------------------------------------------------------------------------------------------
// Moduli: 2^64 and the three largest primes below 2^61.
// ---------------------------------------------------------------------------------------------
static const int NPR = 3;
static const u64 PR[NPR] = {
    2305843009213693951ULL, // 2^61 - 1
    2305843009213693921ULL, // 2^61 - 31
    2305843009213693907ULL  // 2^61 - 45
};

static const u64 M61 = (((u64)1) << 61) - 1;
static const u64 DELTA[NPR] = {1, 31, 45};                    // p_i = 2^61 - DELTA[i]
static const u64 DELTA_MAX = 45;
static const u64 KP[NPR] = {8 * PR[0], 8 * PR[1], 8 * PR[2]}; // multiple of p in [2^63, 2^64)

static inline u64 mulmod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static inline u64 addmod(u64 a, u64 b, u64 m) { return (u64)(((u128)a + b) % m); }
static inline u64 submod(u64 a, u64 b, u64 m) { return (u64)(((u128)a + m - b % m) % m); }
static u64 powmod(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod(r, a, m);
        a = mulmod(a, a, m);
        e >>= 1;
    }
    return r;
}
static u64 invmod(u64 a, u64 p) { return powmod(a % p, p - 2, p); } // p prime
static bool is_prime_u64(u64 n) { // deterministic Miller-Rabin for 64-bit integers
    if (n < 2) return false;
    static const u64 small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 q : small) {
        if (n == q) return true;
        if (n % q == 0) return false;
    }
    u64 dd = n - 1;
    int r = 0;
    while ((dd & 1) == 0) dd >>= 1, ++r;
    for (u64 a : small) {
        u64 x = powmod(a, dd, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int i = 1; i < r; ++i) {
            x = mulmod(x, x, n);
            if (x == n - 1) {
                comp = false;
                break;
            }
        }
        if (comp) return false;
    }
    return true;
}

// Product modulo p = 2^61 - delta with redundant residues: since 2^61 = delta (mod p),
//   a*b = lo61 + 2^61*hi  ==  lo61 + delta*hi   (mod p).
// Requirements (checked when the layout is planned): a < 2^63 and b <= BQ with DELTA_MAX*BQ <= 3*2^59.
// Then a*b < 2^124, hi < 4*BQ, and the result is < 2^61 + 4*delta*BQ <= 2^63 again.
static inline u64 fold_mul(u64 a, u64 b, u64 delta) {
    u128 x = (u128)a * b;
    return ((u64)x & M61) + delta * (u64)(x >> 61);
}
static const u64 FOLD_BQ = (3 * (((u64)1) << 59)) / DELTA_MAX; // largest allowed chunk product

// ---------------------------------------------------------------------------------------------
// Tiny unsigned big integer (base 2^32); used only for the final report and the modulus bound.
// ---------------------------------------------------------------------------------------------
struct Big {
    std::vector<uint32_t> a; // little endian, no leading zero limbs
    Big(u64 v = 0) {
        while (v) {
            a.push_back((uint32_t)v);
            v >>= 32;
        }
    }
    bool zero() const { return a.empty(); }
    void trim() {
        while (!a.empty() && a.back() == 0) a.pop_back();
    }
    static int cmp(const Big& x, const Big& y) {
        if (x.a.size() != y.a.size()) return x.a.size() < y.a.size() ? -1 : 1;
        for (size_t i = x.a.size(); i-- > 0;)
            if (x.a[i] != y.a[i]) return x.a[i] < y.a[i] ? -1 : 1;
        return 0;
    }
    Big operator+(const Big& o) const {
        Big r;
        u64 c = 0;
        for (size_t i = 0; i < std::max(a.size(), o.a.size()) || c; ++i) {
            u64 s = c + (i < a.size() ? a[i] : 0) + (i < o.a.size() ? o.a[i] : 0);
            r.a.push_back((uint32_t)s);
            c = s >> 32;
        }
        r.trim();
        return r;
    }
    Big operator-(const Big& o) const { // requires *this >= o
        Big r;
        int64_t c = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            int64_t s = (int64_t)a[i] - (i < o.a.size() ? o.a[i] : 0) + c;
            if (s < 0) {
                s += ((int64_t)1 << 32);
                c = -1;
            } else
                c = 0;
            r.a.push_back((uint32_t)s);
        }
        r.trim();
        return r;
    }
    Big operator*(const Big& o) const {
        Big r;
        if (zero() || o.zero()) return r;
        r.a.assign(a.size() + o.a.size(), 0);
        for (size_t i = 0; i < a.size(); ++i) {
            u64 c = 0;
            for (size_t j = 0; j < o.a.size() || c; ++j) {
                u64 s = r.a[i + j] + c + (j < o.a.size() ? (u64)a[i] * o.a[j] : 0);
                r.a[i + j] = (uint32_t)s;
                c = s >> 32;
            }
        }
        r.trim();
        return r;
    }
    uint32_t divsmall(uint32_t dv) { // in place; returns remainder
        u64 rem = 0;
        for (size_t i = a.size(); i-- > 0;) {
            u64 cur = (rem << 32) | a[i];
            a[i] = (uint32_t)(cur / dv);
            rem = cur % dv;
        }
        trim();
        return (uint32_t)rem;
    }
    u64 mod64(u64 m) const {
        u128 r = 0;
        for (size_t i = a.size(); i-- > 0;) r = ((r << 32) | a[i]) % m;
        return (u64)r;
    }
    u64 low64() const { return (a.size() > 0 ? (u64)a[0] : 0) | (a.size() > 1 ? (u64)a[1] << 32 : 0); }
    int bits() const {
        if (a.empty()) return 0;
        return (int)(32 * (a.size() - 1)) + (32 - __builtin_clz(a.back()));
    }
    int trailing_zeros() const { // of a nonzero value
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i]) return (int)(32 * i) + __builtin_ctz(a[i]);
        return -1;
    }
    Big shr(int k) const {
        Big r;
        size_t w = k / 32;
        int b = k % 32;
        for (size_t i = w; i < a.size(); ++i) {
            u64 v = a[i] >> b;
            if (b && i + 1 < a.size()) v |= (u64)a[i + 1] << (32 - b);
            r.a.push_back((uint32_t)v);
        }
        r.trim();
        return r;
    }
    static Big pow2(int k) {
        Big r;
        r.a.assign(k / 32 + 1, 0);
        r.a[k / 32] = 1u << (k % 32);
        return r;
    }
    std::string dec() const {
        if (zero()) return "0";
        Big t = *this;
        std::string s;
        while (!t.zero()) {
            uint32_t r = t.divsmall(1000000000u);
            for (int i = 0; i < 9; ++i) {
                s.push_back((char)('0' + r % 10));
                r /= 10;
            }
        }
        while (s.size() > 1 && s.back() == '0') s.pop_back();
        std::reverse(s.begin(), s.end());
        return s;
    }
};
struct SBig { // signed
    bool neg = false;
    Big mag;
    std::string dec() const { return (neg && !mag.zero() ? "-" : "") + mag.dec(); }
};

// ---------------------------------------------------------------------------------------------
// Aligned buffers
// ---------------------------------------------------------------------------------------------
template <class T> struct ABuf {
    T* p = nullptr;
    size_t n = 0;
    ABuf() {}
    ABuf(const ABuf&) = delete;
    ABuf& operator=(const ABuf&) = delete;
    void alloc(size_t cnt) {
        free(p);
        n = cnt;
        size_t bytes = ((cnt * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        p = (T*)aligned_alloc(64, bytes);
        if (!p) {
            fprintf(stderr, "out of memory\n");
            exit(2);
        }
        memset((void*)p, 0, bytes);
    }
    ~ABuf() { free(p); }
};

// ---------------------------------------------------------------------------------------------
// Problem + evaluation plan
// ---------------------------------------------------------------------------------------------
static const int MAXV = 3;  // 32-byte vectors per column vector (physical layout <= 96 bytes)
static const int MAXCH = 6; // chunks (16 physical bytes each)

struct Plan {
    // ---- problem data (plan order: types 0..dout-1 are "outer", dout..d-1 "inner") ----
    int n = 0, N = 0, d = 0, s = 0, xc = 0;
    std::vector<std::vector<int8_t>> R, S; // [d][N], [s][N]
    std::vector<int> etasum;               // per type: eta_i + eta_i'  in {-2,0,2}
    std::vector<int> etaS;                 // per single
    std::vector<int> eps;                  // [N]
    std::vector<std::array<int, 2>> pairRows; // 1-based row numbers in the file
    std::vector<int> singleRows;
    // ---- layout ----
    int k = 0, dout = 0, elo = 0, ehi = 0, cmax = 0, mcols = 0, nch = 0, NV = 0, NW = 0, n3k = 1;
    int ng = 0, W = 0, tstride = 0, gbase = 0;
    u64 P3o = 1, nmajor = 0, termsPerMajor = 0, normLimit = 0;
    bool anyInnerG = false;
    uint8_t colpos[64];
    int poscol[32 * MAXV];
    int ccnt[MAXCH]; // columns in each chunk (chunk c = columns in order, physical bytes 16c .. 16c+ccnt-1)
    ABuf<__m256i> hbase, tab, ELO, Shi, BT, valid;
    std::vector<ABuf<__m256i>*> ZG;
    std::vector<std::vector<int16_t>> gG;
    std::vector<std::vector<uint8_t>> nzG;
    std::vector<uint8_t> nzI;
    std::vector<int16_t> gI;
    std::vector<int> gLO, etaHi;
    ~Plan() {
        for (auto* z : ZG) delete z;
    }
};

struct ColAcc { // one-zero terms of one column: sums of W*g*prod_{l != j} c_l
    u128 p[NPR];  // modulo p_i (lazy, renormalised now and then)
    u64 w64;      // modulo 2^64
    u64 pad_;
};
struct Acc { // per-thread accumulators
    int N = 0, tsz = 0;
    u128 accM[NPR] = {0, 0, 0}; // zero-free terms: sum of 2*W*prod c
    u64 m64 = 0;
    ABuf<ColAcc> col; // [N]
    // Zero-free terms, keyed by (column j, value of c_j): sums of U = W*g*prod_l c_l.
    //   lanes 0..2: U mod p_i (canonical);  lane 3: U/2^6 mod 2^64, only from terms with 2^6 | U.
    // v_j is recovered at the end as sum over values a of (sum of U)/a.
    ABuf<__m256i> T; // [N*(2cmax+1)]
    u64 n0 = 0, n1 = 0, bad = 0, terms = 0, since = 0, nfb = 0;
    void init(const Plan& P) {
        N = P.N;
        tsz = P.N * P.tstride;
        col.alloc(N);
        T.alloc(tsz);
    }
    void normalize() {
        for (int i = 0; i < NPR; ++i) {
            accM[i] %= PR[i];
            for (int j = 0; j < N; ++j) col.p[j].p[i] %= PR[i];
        }
        since = 0;
    }
};

// product of each group of 8 unsigned bytes (values 0..127) -> 4 x u64
static inline __m256i lane_products(__m256i a) {
    const __m256i m8 = _mm256_set1_epi16(0x00FF);
    __m256i w = _mm256_mullo_epi16(_mm256_and_si256(a, m8), _mm256_srli_epi16(a, 8)); // pairs   < 2^14
    __m256i dd = _mm256_madd_epi16(w, _mm256_srli_epi32(w, 16));                       // 4 bytes < 2^28
    return _mm256_mul_epu32(dd, _mm256_srli_epi64(dd, 32));                            // 8 bytes < 2^56
}

// ---------------------------------------------------------------------------------------------
// Fast kernel: all terms of one "outer block" (fixed outer z and high e bits; 2^elo low e states,
// 3^k inner z states each).  NCH = number of product chunks, NW = 256-bit words of an inner bitset.
// ---------------------------------------------------------------------------------------------
template <int NCH, int NW> static void major_fast(const Plan& P, Acc& A, u64 major) {
    enum { NV = (NCH + 1) / 2 };
    const int N = P.N, cmax = P.cmax, stride = P.tstride;
    const unsigned nlo = 1u << P.elo;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i lim = _mm256_set1_epi8((char)(P.k + 1));
    const __m256i nlim = _mm256_set1_epi8((char)(-(P.k + 1)));
    const size_t btRow = (size_t)P.W * NW;
    // lanes 0..2 are reduced modulo p_i after each addition; lane 3 wraps modulo 2^64 (never "reduced":
    // the modulus entry is 0, so whatever the comparison says, 0 is subtracted)
    const __m256i PV = _mm256_set_epi64x(0, (long long)PR[2], (long long)PR[1], (long long)PR[0]);
    const __m256i PM1 =
        _mm256_set_epi64x(INT64_MAX, (long long)(PR[2] - 1), (long long)(PR[1] - 1), (long long)(PR[0] - 1));
    const __m256i* const BT = P.BT.p;
    const __m256i* const TAB = P.tab.p;
    ColAcc* const col = A.col.p;
    __m256i* const T = A.T.p;
    int ccnt[NCH];
    for (int c = 0; c < NCH; ++c) ccnt[c] = P.ccnt[c];
    u64 n0 = 0, n1 = 0, bad = 0, nfb = 0;

    // ---- base vector of this block ----
    __m256i h0[NV];
    for (int v = 0; v < NV; ++v) h0[v] = P.hbase.p[v];
    int g0 = P.gbase, nz0 = 0;
    const u64 hi = major / P.P3o;
    u64 zo = major % P.P3o;
    const unsigned par0 = (unsigned)__builtin_popcountll(hi) & 1u;
    for (u64 b = hi; b; b &= b - 1) {
        int i = __builtin_ctzll(b);
        const __m256i* sp = P.Shi.p + (size_t)i * NV;
        for (int v = 0; v < NV; ++v) h0[v] = _mm256_sub_epi8(h0[v], sp[v]);
        g0 -= 2 * P.etaHi[i];
    }
    for (int g = 0; g < P.ng; ++g) {
        unsigned dg = (unsigned)(zo % 243);
        zo /= 243;
        const __m256i* zp = P.ZG[g]->p + (size_t)dg * NV;
        for (int v = 0; v < NV; ++v) h0[v] = _mm256_add_epi8(h0[v], zp[v]);
        g0 += P.gG[g][dg];
        nz0 += P.nzG[g][dg];
    }

    for (unsigned u = 0; u < nlo; ++u) {
        __m256i h[NV];
        const __m256i* el = P.ELO.p + (size_t)u * NV;
        for (int v = 0; v < NV; ++v) h[v] = _mm256_add_epi8(h0[v], el[v]);
        const int gO = g0 + P.gLO[u];
        const unsigned par = par0 ^ ((unsigned)__builtin_popcount(u) & 1u);

        // ---- scan: which inner states have at least one / at least two zero columns ----
        alignas(32) uint8_t hb[32 * NV];
        for (int v = 0; v < NV; ++v) {
            __m256i t = _mm256_min_epi8(_mm256_max_epi8(h[v], nlim), lim);
            _mm256_store_si256((__m256i*)(hb + 32 * v), _mm256_add_epi8(t, lim));
        }
        __m256i one[NW], two[NW];
        for (int w = 0; w < NW; ++w) one[w] = two[w] = zero;
        {
            const __m256i* row = BT; // bitset rows of column 0, 1, ... (chunk c holds consecutive columns)
            for (int c = 0; c < NCH; ++c) {
                const uint8_t* hp = hb + 16 * c;
                for (int i = 0; i < ccnt[c]; ++i, row += btRow) {
                    const __m256i* B = row + (size_t)hp[i] * NW;
                    for (int w = 0; w < NW; ++w) {
                        __m256i b = _mm256_load_si256(B + w);
                        two[w] = _mm256_or_si256(two[w], _mm256_and_si256(one[w], b));
                        one[w] = _mm256_or_si256(one[w], b);
                    }
                }
            }
        }
        alignas(32) u64 m1[4 * NW], m0[4 * NW];
        for (int w = 0; w < NW; ++w) {
            _mm256_store_si256((__m256i*)(m1 + 4 * w), _mm256_andnot_si256(two[w], one[w]));
            _mm256_store_si256((__m256i*)(m0 + 4 * w), _mm256_andnot_si256(one[w], P.valid.p[w]));
        }
        for (int wi = 0; wi < 4 * NW; ++wi) {
            n1 += (u64)__builtin_popcountll(m1[wi]);
            n0 += (u64)__builtin_popcountll(m0[wi]);
        }

        // ---- terms with exactly one zero column: contribute W*g*prod_{l != j0} c_l to v_j0 ----
        if (P.anyInnerG || gO != 0) {
            for (int wi = 0; wi < 4 * NW; ++wi) {
                u64 bits = m1[wi];
                while (bits) {
                    const unsigned x = (unsigned)wi * 64u + (unsigned)__builtin_ctzll(bits);
                    bits &= bits - 1;
                    const __m256i* tx = TAB + (size_t)x * NV;
                    alignas(32) u64 lanes[4 * NV];
                    unsigned zany = 0, sg = 0, pos = 0, zc = 0;
                    for (int v = 0; v < NV; ++v) {
                        __m256i c = _mm256_add_epi8(h[v], _mm256_load_si256(tx + v));
                        __m256i zm = _mm256_cmpeq_epi8(c, zero);
                        unsigned mk = (unsigned)_mm256_movemask_epi8(zm);
                        zc += (unsigned)__builtin_popcount(mk);
                        pos += mk ? 32u * (unsigned)v : 0u;
                        zany |= mk;
                        c = _mm256_sub_epi8(c, zm); // the zero entry becomes 1
                        sg ^= (unsigned)_mm256_movemask_epi8(c);
                        _mm256_store_si256((__m256i*)(lanes + 4 * v), lane_products(_mm256_abs_epi8(c)));
                    }
                    if (__builtin_expect(zc != 1, 0)) {
                        ++bad;
                        continue;
                    }
                    pos += (unsigned)__builtin_ctz(zany);
                    const int j0 = P.poscol[pos];
                    if (__builtin_expect(j0 < 0, 0)) {
                        ++bad;
                        continue;
                    }
                    u64 q[NCH];
                    for (int c = 0; c < NCH; ++c) q[c] = lanes[2 * c] * lanes[2 * c + 1];
                    const int nz = nz0 + P.nzI[x];
                    const int g = gO + P.gI[x];
                    const unsigned neg =
                        (par + (unsigned)nz + (unsigned)(g < 0) + (unsigned)__builtin_popcount(sg)) & 1u;
                    const u64 f = (u64)(g < 0 ? -g : g) << nz;
                    ColAcc& ca = col[j0];
                    u64 y = q[0];
                    for (int c = 1; c < NCH; ++c) y *= q[c];
                    y *= f;
                    ca.w64 += neg ? (0 - y) : y;
                    for (int i = 0; i < NPR; ++i) {
                        u64 X = q[0];
                        for (int c = 1; c < NCH; ++c) X = fold_mul(X, q[c], DELTA[i]);
                        X = neg ? KP[i] - X : X;
                        ca.p[i] += (u128)X * f;
                    }
                }
            }
        }

        // ---- zero-free terms: contribute to per(M) and to every v_j ----
        for (int wi = 0; wi < 4 * NW; ++wi) {
            u64 bits = m0[wi];
            while (bits) {
                const unsigned x = (unsigned)wi * 64u + (unsigned)__builtin_ctzll(bits);
                bits &= bits - 1;
                const __m256i* tx = TAB + (size_t)x * NV;
                alignas(32) u64 lanes[4 * NV];
                alignas(32) int8_t cb[32 * NV];
                unsigned zany = 0, sg = 0;
                for (int v = 0; v < NV; ++v) {
                    __m256i c = _mm256_add_epi8(h[v], _mm256_load_si256(tx + v));
                    zany |= (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(c, zero));
                    sg ^= (unsigned)_mm256_movemask_epi8(c);
                    _mm256_store_si256((__m256i*)(cb + 32 * v), c);
                    _mm256_store_si256((__m256i*)(lanes + 4 * v), lane_products(_mm256_abs_epi8(c)));
                }
                if (__builtin_expect(zany != 0, 0)) {
                    ++bad;
                    continue;
                }
                u64 q[NCH];
                for (int c = 0; c < NCH; ++c) q[c] = lanes[2 * c] * lanes[2 * c + 1];
                const int nz = nz0 + P.nzI[x];
                const int g = gO + P.gI[x];
                const unsigned negW = (par + (unsigned)nz + (unsigned)__builtin_popcount(sg)) & 1u;
                u64 y = q[0];
                for (int c = 1; c < NCH; ++c) y *= q[c];
                const u64 ysh = y << (nz + 1);
                A.m64 += negW ? (0 - ysh) : ysh;
                u64 X[NPR];
                for (int i = 0; i < NPR; ++i) {
                    u64 xx = q[0];
                    for (int c = 1; c < NCH; ++c) xx = fold_mul(xx, q[c], DELTA[i]);
                    X[i] = xx;
                    const u64 xs = negW ? KP[i] - xx : xx;
                    A.accM[i] += (u128)xs << (nz + 1);
                }
                if (g != 0) {
                    const unsigned neg = negW ^ (unsigned)(g < 0);
                    const u64 f = (u64)(g < 0 ? -g : g) << nz; // < 2^40
                    u64 r[NPR];
                    for (int i = 0; i < NPR; ++i) {
                        u64 t = fold_mul(X[i], f, DELTA[i]); // < 2^61 + 2^48
                        t -= (t >> 61) * PR[i];
                        t -= (t >= PR[i]) ? PR[i] : 0;
                        r[i] = neg ? PR[i] - t : t; // in [0, p]
                    }
                    // U = W*g*prod c modulo 2^128
                    u128 U = q[0];
                    for (int c = 1; c < NCH; ++c) U *= q[c];
                    U *= (u128)f;
                    if (neg) U = 0 - U;
                    u64 r64 = 0;
                    if (__builtin_expect(((u64)U & 63) == 0, 1)) {
                        r64 = (u64)(U >> 6); // U/2^6 modulo 2^64, exact because 2^6 | U
                    } else {
                        // rare: add W*g*prod_{l != j} c_l (mod 2^64) to every v_j directly
                        // (signed c_l here, so only the sign of W*g is applied separately)
                        ++nfb;
                        u64 pre[65];
                        const unsigned negWg = (par + (unsigned)nz + (unsigned)(g < 0)) & 1u;
                        u64 run = negWg ? (0 - f) : f;
                        for (int qc = 0; qc < N; ++qc) {
                            pre[qc] = run;
                            run *= (u64)(int64_t)cb[P.colpos[qc]];
                        }
                        run = 1;
                        for (int qc = N; qc-- > 0;) {
                            col[qc].w64 += pre[qc] * run;
                            run *= (u64)(int64_t)cb[P.colpos[qc]];
                        }
                    }
                    const __m256i val =
                        _mm256_set_epi64x((long long)r64, (long long)r[2], (long long)r[1], (long long)r[0]);
                    __m256i* Tq = T + cmax; // entry (column 0, value 0)
                    for (int c = 0; c < NCH; ++c) {
                        const int8_t* cc = cb + 16 * c;
                        for (int i = 0; i < ccnt[c]; ++i, Tq += stride) {
                            __m256i* e = Tq + (int)cc[i];
                            __m256i t = _mm256_add_epi64(_mm256_load_si256(e), val);
                            t = _mm256_sub_epi64(t, _mm256_and_si256(_mm256_cmpgt_epi64(t, PM1), PV));
                            _mm256_store_si256(e, t);
                        }
                    }
                }
            }
        }
    }
    A.n0 += n0;
    A.n1 += n1;
    A.bad += bad;
    A.nfb += nfb;
    A.terms += (u64)nlo * (u64)P.n3k;
}

typedef void (*MajorFn)(const Plan&, Acc&, u64);
static MajorFn pick_kernel(int nch, int NW) {
    static const MajorFn tbl[MAXCH][3] = {
        {major_fast<1, 1>, major_fast<1, 3>, major_fast<1, 9>}, {major_fast<2, 1>, major_fast<2, 3>, major_fast<2, 9>},
        {major_fast<3, 1>, major_fast<3, 3>, major_fast<3, 9>}, {major_fast<4, 1>, major_fast<4, 3>, major_fast<4, 9>},
        {major_fast<5, 1>, major_fast<5, 3>, major_fast<5, 9>}, {major_fast<6, 1>, major_fast<6, 3>, major_fast<6, 9>}};
    const int wi = NW == 1 ? 0 : NW == 3 ? 1 : NW == 9 ? 2 : -1;
    if (nch < 1 || nch > MAXCH || wi < 0) return nullptr;
    return tbl[nch - 1][wi];
}

// ---------------------------------------------------------------------------------------------
// Results: residues modulo m_0 = 2^64, m_1..m_3 = primes
// ---------------------------------------------------------------------------------------------
struct Res {
    u64 M[4] = {0, 0, 0, 0};
    std::vector<u64> v[4];
    u64 n0 = 0, n1 = 0, terms = 0, nfb = 0;
};

static u64 inv_odd64(u64 a) { // inverse of an odd number modulo 2^64 (Newton iteration)
    u64 x = a;
    for (int i = 0; i < 6; ++i) x *= 2 - a * x;
    return x;
}

// Turn the per-thread accumulators into residues of per(M) and v_j. Returns number of internal errors.
static u64 finalize(const Plan& P, std::vector<Acc*>& accs, Res& out) {
    const int N = P.N, cmax = P.cmax, stride = P.tstride;
    u64 errors = 0;
    for (int m = 0; m < 4; ++m) out.v[m].assign(N, 0);
    out.n0 = out.n1 = out.terms = out.nfb = 0;
    for (Acc* a : accs) {
        out.nfb += a->nfb;
        out.n0 += a->n0;
        out.n1 += a->n1;
        out.terms += a->terms;
        errors += a->bad;
    }
    // primes
    for (int i = 0; i < NPR; ++i) {
        const u64 p = PR[i];
        u64 sM = 0;
        for (Acc* a : accs) sM = addmod(sM, (u64)(a->accM[i] % p), p);
        out.M[i + 1] = sM;
        for (int j = 0; j < N; ++j) {
            u64 sv = 0;
            for (Acc* a : accs) sv = addmod(sv, (u64)(a->col.p[j].p[i] % p), p);
            for (int c = -cmax; c <= cmax; ++c) {
                u64 ts = 0;
                for (Acc* a : accs) {
                    alignas(32) u64 lane[4];
                    _mm256_store_si256((__m256i*)lane, a->T.p[(size_t)j * stride + (c + cmax)]);
                    ts = addmod(ts, lane[i] % p, p);
                }
                if (c == 0) {
                    if (ts != 0) ++errors;
                    continue;
                }
                if (ts == 0) continue;
                u64 ic = invmod((u64)(c < 0 ? -c : c), p);
                if (c < 0) ic = p - ic;
                sv = addmod(sv, mulmod(ts, ic, p), p);
            }
            out.v[i + 1][j] = sv;
        }
    }
    // 2^64
    {
        u64 sM = 0;
        for (Acc* a : accs) sM += a->m64;
        out.M[0] = sM;
        for (int j = 0; j < N; ++j) {
            u64 sv = 0;
            for (Acc* a : accs) sv += a->col.p[j].w64;
            for (int c = -cmax; c <= cmax; ++c) {
                u64 ts = 0; // = sum of U/2^6 (mod 2^64) over the terms having c_j = c
                for (Acc* a : accs) {
                    alignas(32) u64 lane[4];
                    _mm256_store_si256((__m256i*)lane, a->T.p[(size_t)j * stride + (c + cmax)]);
                    ts += lane[3];
                }
                if (c == 0) {
                    if (ts != 0) ++errors;
                    continue;
                }
                // c = +-2^k2 * odd, k2 <= 5:  sum of U/c = (sum of U/2^6) * 2^(6-k2) / (+-odd), an exact
                // division of integers, so it may be done with the inverse of the odd part modulo 2^64
                const int ac = c < 0 ? -c : c;
                const int k2 = __builtin_ctz((unsigned)ac);
                const u64 odd = (u64)(ac >> k2);
                const u64 io = inv_odd64(c < 0 ? (0 - odd) : odd);
                sv += (ts << (6 - k2)) * io;
            }
            out.v[0][j] = sv;
        }
    }
    return errors;
}

// ---------------------------------------------------------------------------------------------
// Naive kernel for --slowcheck: same block of terms, straight from the definition of c, W, g.
// No tables, no SIMD, no folding, no modular inverses: plain integers and (u128) % p.
// ---------------------------------------------------------------------------------------------
static inline u64 smod(long long v, u64 p) { // signed -> [0,p)
    long long r = v % (long long)p;
    if (r < 0) r += (long long)p;
    return (u64)r;
}
static void major_slow(const Plan& P, Res& out, u64 major) {
    const int N = P.N, d = P.d, s = P.s, dout = P.dout, k = P.k;
    std::vector<int> e(s, 1), z(d, 0), c0(N), c(N);
    u64 hi = major / P.P3o, zo = major % P.P3o;
    for (int t = 0; t < dout; ++t) {
        z[t] = (int)(zo % 3) - 1;
        zo /= 3;
    }
    for (int b = 0; b < P.ehi; ++b) e[1 + P.elo + b] = ((hi >> b) & 1) ? -1 : 1;
    std::vector<u64> pre(N + 1), suf(N + 1);
    for (u64 u = 0; u < ((u64)1 << P.elo); ++u) {
        for (int b = 0; b < P.elo; ++b) e[1 + b] = ((u >> b) & 1) ? -1 : 1;
        int signE = 1, gE = 0;
        for (int i = 0; i < s; ++i) {
            signE *= e[i];
            gE += P.etaS[i] * e[i];
        }
        for (int l = 0; l < N; ++l) {
            int twice = 0;
            for (int i = 0; i < s; ++i) twice += e[i] * P.S[i][l];
            if (twice % 2 != 0) {
                fprintf(stderr, "internal error: odd single-row sum\n");
                exit(4);
            }
            int v = twice / 2;
            for (int t = 0; t < dout; ++t) v += z[t] * P.R[t][l];
            c0[l] = v;
        }
        for (int x = 0; x < P.n3k; ++x) {
            int xx = x;
            for (int i = 0; i < k; ++i) {
                z[dout + i] = xx % 3 - 1;
                xx /= 3;
            }
            int zeros = 0, j0 = -1;
            for (int l = 0; l < N; ++l) {
                int v = c0[l];
                for (int i = 0; i < k; ++i) v += z[dout + i] * P.R[dout + i][l];
                c[l] = v;
                if (v == 0) {
                    ++zeros;
                    j0 = l;
                }
            }
            ++out.terms;
            if (zeros >= 2) continue;
            long long Wt = signE; // W(z,e)
            int g = gE;
            for (int t = 0; t < d; ++t) {
                if (z[t] == 0) Wt *= -2;
                g += P.etasum[t] * z[t];
            }
            if (zeros == 1)
                ++out.n1;
            else
                ++out.n0;
            for (int m = 0; m < 4; ++m) {
                if (m == 0) { // modulo 2^64, wrapping
                    if (zeros == 1) {
                        u64 pr = (u64)(Wt * g);
                        for (int l = 0; l < N; ++l)
                            if (l != j0) pr *= (u64)(long long)c[l];
                        out.v[0][j0] += pr;
                    } else {
                        pre[0] = 1;
                        for (int l = 0; l < N; ++l) pre[l + 1] = pre[l] * (u64)(long long)c[l];
                        suf[N] = 1;
                        for (int l = N; l-- > 0;) suf[l] = suf[l + 1] * (u64)(long long)c[l];
                        out.M[0] += (u64)(2 * Wt) * pre[N];
                        for (int j = 0; j < N; ++j) out.v[0][j] += (u64)(Wt * g) * pre[j] * suf[j + 1];
                    }
                } else {
                    const u64 p = PR[m - 1];
                    const u64 wg = smod(Wt * g, p);
                    if (zeros == 1) {
                        u64 pr = wg;
                        for (int l = 0; l < N; ++l)
                            if (l != j0) pr = mulmod(pr, smod(c[l], p), p);
                        out.v[m][j0] = addmod(out.v[m][j0], pr, p);
                    } else {
                        pre[0] = 1;
                        for (int l = 0; l < N; ++l) pre[l + 1] = mulmod(pre[l], smod(c[l], p), p);
                        suf[N] = 1;
                        for (int l = N; l-- > 0;) suf[l] = mulmod(suf[l + 1], smod(c[l], p), p);
                        out.M[m] = addmod(out.M[m], mulmod(smod(2 * Wt, p), pre[N], p), p);
                        for (int j = 0; j < N; ++j)
                            out.v[m][j] = addmod(out.v[m][j], mulmod(wg, mulmod(pre[j], suf[j + 1], p), p), p);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------------------
static void die(const char* fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
#include <cstdarg>
static void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ERROR: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    fflush(stdout);
    exit(2);
}

static std::vector<std::string> read_matrix(const char* path) {
    std::ifstream in(path);
    if (!in) die("cannot open '%s'", path);
    std::vector<std::string> cand;
    std::string line;
    size_t ignored = 0;
    while (std::getline(in, line)) {
        size_t b = 0, e = line.size();
        while (b < e && (line[b] == ' ' || line[b] == '\t')) ++b;
        while (e > b && (line[e - 1] == ' ' || line[e - 1] == '\t' || line[e - 1] == '\r')) --e;
        std::string t = line.substr(b, e - b);
        bool ok = !t.empty();
        for (char ch : t)
            if (ch != '+' && ch != '-') ok = false;
        if (ok)
            cand.push_back(t);
        else if (!t.empty())
            ++ignored;
    }
    if (cand.empty()) die("no line consisting only of '+' and '-' found in '%s'", path);
    // n = the length L for which exactly L candidate lines of length L exist (must be unique)
    std::map<size_t, size_t> cnt;
    for (auto& t : cand) cnt[t.size()]++;
    size_t n = 0;
    int hits = 0;
    for (auto& kv : cnt)
        if (kv.first == kv.second) {
            n = kv.first;
            ++hits;
        }
    if (hits != 1) {
        std::string desc;
        for (auto& kv : cnt) desc += " " + std::to_string(kv.second) + " line(s) of length " + std::to_string(kv.first) + ";";
        die("input is not n lines of n characters '+'/'-': found%s", desc.c_str());
    }
    std::vector<std::string> rows;
    size_t dropped = 0;
    for (auto& t : cand)
        if (t.size() == n)
            rows.push_back(t);
        else
            ++dropped;
    if (dropped)
        fprintf(stderr, "WARNING: ignored %zu '+/-' line(s) whose length is not n = %zu\n", dropped, n);
    if (ignored) fprintf(stderr, "note: ignored %zu non-matrix line(s)\n", ignored);
    return rows;
}

static u64 fnv1a(const std::vector<std::string>& rows) {
    u64 h = 1469598103934665603ULL;
    for (auto& r : rows) {
        for (char ch : r) {
            h ^= (unsigned char)ch;
            h *= 1099511628211ULL;
        }
        h ^= (unsigned char)'\n';
        h *= 1099511628211ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------------------------
// Structure detection and plan construction
// ---------------------------------------------------------------------------------------------
struct Opts {
    int threads = 0, inner = 5, elo = 8, chunk = 0;
    u64 sample = 1, offset = 0, normLimit = 0;
    bool slowcheck = false, quiet = false;
    const char* path = nullptr;
};

static void detect_structure(const std::vector<std::string>& rows, Plan& P) {
    const int n = (int)rows.size();
    if (n < 3) die("n = %d is too small (need n >= 3)", n);
    const int N = n - 1;
    if (N % 2 != 0) die("structure: n-1 = %d is odd; the bordered method needs n-1 even", N);
    P.n = n;
    P.N = N;
    std::map<std::string, std::vector<int>> groups;
    for (int i = 0; i < N; ++i) groups[rows[i].substr(0, N)].push_back(i);
    std::vector<std::array<int, 2>> pairs;
    std::vector<int> singles;
    for (auto& kv : groups) {
        if (kv.second.size() > 2) {
            std::string lst;
            for (int i : kv.second) lst += " " + std::to_string(i + 1);
            die("structure: rows%s (restricted to columns 1..%d) are identical: a group of %zu > 2 rows", lst.c_str(),
                N, kv.second.size());
        }
        if (kv.second.size() == 2)
            pairs.push_back({kv.second[0], kv.second[1]});
        else
            singles.push_back(kv.second[0]);
    }
    std::sort(singles.begin(), singles.end());
    std::sort(pairs.begin(), pairs.end());
    if (singles.empty()) die("structure: no single (unpaired) row among rows 1..%d; need an even number >= 2", N);
    if (singles.size() % 2 != 0) die("structure: the number of single rows is odd (%zu)", singles.size());
    auto sgn = [&](int i, int j) { return rows[i][j] == '+' ? 1 : -1; };
    // types whose two border entries are equal come first (they become "outer" types when possible)
    std::stable_sort(pairs.begin(), pairs.end(), [&](const std::array<int, 2>& a, const std::array<int, 2>& b) {
        bool ea = sgn(a[0], N) + sgn(a[1], N) != 0, eb = sgn(b[0], N) + sgn(b[1], N) != 0;
        return ea > eb;
    });
    P.d = (int)pairs.size();
    P.s = (int)singles.size();
    for (auto& pr : pairs) {
        std::vector<int8_t> r(N);
        for (int l = 0; l < N; ++l) r[l] = (int8_t)sgn(pr[0], l);
        P.R.push_back(r);
        P.etasum.push_back(sgn(pr[0], N) + sgn(pr[1], N));
        P.pairRows.push_back({pr[0] + 1, pr[1] + 1});
    }
    for (int i : singles) {
        std::vector<int8_t> r(N);
        for (int l = 0; l < N; ++l) r[l] = (int8_t)sgn(i, l);
        P.S.push_back(r);
        P.etaS.push_back(sgn(i, N));
        P.singleRows.push_back(i + 1);
    }
    P.eps.resize(N);
    for (int l = 0; l < N; ++l) P.eps[l] = sgn(N, l);
    P.xc = sgn(N, N);
}

static void build_plan(Plan& P, const Opts& o) {
    const int N = P.N, d = P.d, s = P.s;
    if (N > 64) die("unsupported size: n-1 = %d > 64", N);
    const long double log2terms = d * std::log2((long double)3) + (s - 1);
    if (log2terms > 61.5L) die("unsupported: 3^d * 2^(s-1) = 2^%.1Lf terms", log2terms);
    P.k = std::min(d, std::max(0, std::min(o.inner, 7)));
    P.dout = d - P.k;
    P.elo = std::min(s - 1, std::max(0, std::min(o.elo, 16)));
    P.ehi = s - 1 - P.elo;
    P.cmax = N / 2; // |c_l| <= d + s/2 = N/2
    // columns per chunk: cmax^mcols <= FOLD_BQ (see fold_mul), at most 16 (two 8-byte lanes)
    if (P.cmax >= 64) die("unsupported: column sums up to %d", P.cmax);
    {
        int m = 0;
        u64 prod = 1;
        while (m < 16 && prod <= FOLD_BQ / (u64)P.cmax) {
            prod *= (u64)P.cmax;
            ++m;
        }
        if (o.chunk > 0) m = std::min(m, o.chunk);
        if (m < 1) die("internal: no room for a column in a chunk");
        P.mcols = m;
    }
    P.nch = (N + P.mcols - 1) / P.mcols;
    if (P.nch > MAXCH) die("unsupported layout: %d chunks of <= %d columns needed, at most %d supported", P.nch, P.mcols, MAXCH);
    P.NV = (P.nch + 1) / 2;
    for (int i = 0; i < 32 * MAXV; ++i) P.poscol[i] = -1;
    for (int c = 0; c < MAXCH; ++c) P.ccnt[c] = 0;
    for (int c = 0; c < P.nch; ++c) {
        int lo = (int)((long long)c * N / P.nch), hi = (int)((long long)(c + 1) * N / P.nch);
        if (hi - lo > P.mcols || hi - lo > 16) die("internal: chunk too large");
        P.ccnt[c] = hi - lo;
        for (int l = lo; l < hi; ++l) {
            int pos = 16 * c + (l - lo);
            P.colpos[l] = (uint8_t)pos;
            P.poscol[pos] = l;
        }
    }
    const int NV = P.NV, k = P.k;
    P.n3k = 1;
    for (int i = 0; i < k; ++i) P.n3k *= 3;
    P.NW = (P.n3k + 255) / 256;
    P.W = 2 * k + 3;
    P.tstride = 2 * P.cmax + 1;
    P.P3o = 1;
    for (int i = 0; i < P.dout; ++i) P.P3o *= 3;
    P.nmajor = P.P3o << P.ehi;
    P.termsPerMajor = ((u64)1 << P.elo) * (u64)P.n3k;
    // u128 accumulators: each addend < 2^64 * mult, mult <= max(N,2) << d
    {
        u64 mult = (u64)std::max(N, 2);
        int fb = 64 - __builtin_clzll(mult) + d;
        if (fb > 40) die("unsupported: d = %d too large for the accumulator layout", d);
        P.normLimit = (u64)1 << (63 - fb);
        if (P.termsPerMajor > P.normLimit) die("unsupported: block too large for the accumulator layout");
        if (o.normLimit > 0 && o.normLimit < P.normLimit) P.normLimit = std::max(o.normLimit, P.termsPerMajor);
    }
    auto addrow = [&](int8_t* dst, const std::vector<int8_t>& row, int mult) {
        for (int l = 0; l < N; ++l) dst[P.colpos[l]] = (int8_t)(dst[P.colpos[l]] + mult * row[l]);
    };
    // hbase: (sum of single rows)/2 on real columns, 1 on padding bytes
    P.hbase.alloc(NV);
    {
        int8_t* hb = (int8_t*)P.hbase.p;
        for (int i = 0; i < 32 * NV; ++i) hb[i] = 1;
        for (int l = 0; l < N; ++l) {
            int t = 0;
            for (int i = 0; i < s; ++i) t += P.S[i][l];
            if (t % 2 != 0) die("internal: odd column sum over single rows");
            hb[P.colpos[l]] = (int8_t)(t / 2);
        }
    }
    P.gbase = 0;
    for (int i = 0; i < s; ++i) P.gbase += P.etaS[i];
    // low e bits: single rows 1..elo
    P.ELO.alloc(((size_t)1 << P.elo) * NV);
    P.gLO.assign((size_t)1 << P.elo, 0);
    for (u64 u = 0; u < ((u64)1 << P.elo); ++u) {
        int8_t* dst = (int8_t*)(P.ELO.p + u * NV);
        for (int b = 0; b < P.elo; ++b)
            if ((u >> b) & 1) {
                addrow(dst, P.S[1 + b], -1);
                P.gLO[u] -= 2 * P.etaS[1 + b];
            }
    }
    // high e bits: single rows elo+1..s-1
    P.Shi.alloc((size_t)std::max(P.ehi, 1) * NV);
    P.etaHi.assign(P.ehi, 0);
    for (int b = 0; b < P.ehi; ++b) {
        addrow((int8_t*)(P.Shi.p + (size_t)b * NV), P.S[1 + P.elo + b], 1);
        P.etaHi[b] = P.etaS[1 + P.elo + b];
    }
    // outer z groups of up to 5 types (base-243 digits of the outer z index)
    P.ng = (P.dout + 4) / 5;
    for (int g = 0; g < P.ng; ++g) {
        int t0 = 5 * g, sz = std::min(5, P.dout - t0), cnt = 1;
        for (int i = 0; i < sz; ++i) cnt *= 3;
        auto* buf = new ABuf<__m256i>();
        buf->alloc((size_t)cnt * NV);
        std::vector<int16_t> gg(cnt, 0);
        std::vector<uint8_t> nzv(cnt, 0);
        for (int x = 0; x < cnt; ++x) {
            int xx = x;
            for (int i = 0; i < sz; ++i) {
                int z = xx % 3 - 1;
                xx /= 3;
                if (z == 0)
                    nzv[x]++;
                else
                    addrow((int8_t*)(buf->p + (size_t)x * NV), P.R[t0 + i], z);
                gg[x] = (int16_t)(gg[x] + P.etasum[t0 + i] * z);
            }
        }
        P.ZG.push_back(buf);
        P.gG.push_back(gg);
        P.nzG.push_back(nzv);
    }
    // inner table
    P.tab.alloc((size_t)P.n3k * NV);
    P.nzI.assign(P.n3k, 0);
    P.gI.assign(P.n3k, 0);
    P.anyInnerG = false;
    for (int i = 0; i < k; ++i)
        if (P.etasum[P.dout + i] != 0) P.anyInnerG = true;
    for (int x = 0; x < P.n3k; ++x) {
        int xx = x;
        for (int i = 0; i < k; ++i) {
            int z = xx % 3 - 1;
            xx /= 3;
            if (z == 0)
                P.nzI[x]++;
            else
                addrow((int8_t*)(P.tab.p + (size_t)x * NV), P.R[P.dout + i], z);
            P.gI[x] = (int16_t)(P.gI[x] + P.etasum[P.dout + i] * z);
        }
    }
    // bitsets: BT[q][u] = { x : tab[x][q] == -(u-(k+1)) }, u in [1,2k+1]; u = 0 and u = 2k+2 stay empty
    P.BT.alloc((size_t)N * P.W * P.NW);
    for (int q = 0; q < N; ++q)
        for (int x = 0; x < P.n3k; ++x) {
            int v = ((const int8_t*)(P.tab.p + (size_t)x * NV))[P.colpos[q]];
            if (v < -k || v > k) die("internal: inner table entry out of range");
            int u = -v + (k + 1);
            u64* w = (u64*)(P.BT.p + ((size_t)q * P.W + u) * P.NW);
            w[x >> 6] |= (u64)1 << (x & 63);
        }
    P.valid.alloc(P.NW);
    for (int x = 0; x < P.n3k; ++x) ((u64*)P.valid.p)[x >> 6] |= (u64)1 << (x & 63);
}

// ---------------------------------------------------------------------------------------------
// Chinese remaindering for the report
// ---------------------------------------------------------------------------------------------
static Big modulus_product() {
    Big m = Big::pow2(64);
    for (int i = 0; i < NPR; ++i) m = m * Big(PR[i]);
    return m;
}
static SBig crt_signed(const u64 r[4]) { // the unique integer in (-M/2, M/2] with the given residues
    const u64 p1 = PR[0], p2 = PR[1], p3 = PR[2];
    const u64 r0 = r[0];
    auto R1 = [](u64 p) { return (u64)((((u128)1) << 64) % p); };
    u64 d1 = mulmod(submod(r[1], r0 % p1, p1), invmod(R1(p1), p1), p1);
    u64 t2 = mulmod(submod(r[2], r0 % p2, p2), invmod(R1(p2), p2), p2);
    u64 d2 = mulmod(submod(t2, d1 % p2, p2), invmod(p1 % p2, p2), p2);
    u64 t3 = mulmod(submod(r[3], r0 % p3, p3), invmod(R1(p3), p3), p3);
    t3 = mulmod(submod(t3, d1 % p3, p3), invmod(p1 % p3, p3), p3);
    u64 d3 = mulmod(submod(t3, d2 % p3, p3), invmod(p2 % p3, p3), p3);
    Big x = Big(d3) * Big(p2) + Big(d2);
    x = x * Big(p1) + Big(d1);
    x = x * Big::pow2(64) + Big(r0);
    Big M = modulus_product();
    SBig out;
    if (Big::cmp(x + x, M) > 0) {
        out.neg = true;
        out.mag = M - x;
    } else
        out.mag = x;
    return out;
}
static bool residues_match(const SBig& v, const u64 r[4]) {
    u64 a0 = v.mag.low64();
    if (v.neg) a0 = 0 - a0;
    if (a0 != r[0]) return false;
    for (int i = 0; i < NPR; ++i) {
        u64 a = v.mag.mod64(PR[i]);
        if (v.neg && a) a = PR[i] - a;
        if (a != r[i + 1]) return false;
    }
    return true;
}
static Big factorial(int n) {
    Big f(1);
    for (int i = 2; i <= n; ++i) f = f * Big((u64)i);
    return f;
}
static int efun(int n) { // e(n) = n - floor(log2(n+1))
    int L = 0;
    while (((u64)1 << (L + 1)) <= (u64)n + 1) ++L;
    return n - L;
}

static double thread_cpu_seconds() {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void usage() {
    fprintf(stderr,
            "usage: verify_bordered [options] matrix.txt\n"
            "  matrix.txt        n lines of n characters '+'/'-' (other lines are ignored)\n"
            "  --threads T       OpenMP threads (default: all)\n"
            "  --sample K        timing run: evaluate only every K-th outer block, print ns/term and a\n"
            "                    projected full run time; gives NO verdict (exit code 3)\n"
            "  --sample-offset O first block of a --sample run (default 0)\n"
            "  --slowcheck       also evaluate the same blocks with a naive scalar kernel and compare\n"
            "  --inner k         number of inner types, 0..7 (default 5)\n"
            "  --elo-bits b      single-row signs handled inside a block, 0..16 (default 8)\n"
            "  --chunk-cols m    cap on columns per product chunk (testing; default: largest safe value)\n"
            "  --norm-limit L    reduce the lazy 128-bit accumulators at least every L terms (testing)\n"
            "  --moduli          print the moduli and exit\n"
            "  --quiet           do not print the v_j residue table and the exact y_j values\n"
            "exit code: 0 per(A) = +-2^e(n); 1 it is not; 2 bad input/structure/usage; 3 sample run;\n"
            "           4 internal consistency failure\n");
}

int main(int argc, char** argv) {
    Opts o;
    bool only_moduli = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) die("option %s needs a value", name);
            return argv[++i];
        };
        if (a == "--threads")
            o.threads = atoi(need("--threads"));
        else if (a == "--sample")
            o.sample = strtoull(need("--sample"), nullptr, 10);
        else if (a == "--sample-offset")
            o.offset = strtoull(need("--sample-offset"), nullptr, 10);
        else if (a == "--inner")
            o.inner = atoi(need("--inner"));
        else if (a == "--elo-bits")
            o.elo = atoi(need("--elo-bits"));
        else if (a == "--chunk-cols")
            o.chunk = atoi(need("--chunk-cols"));
        else if (a == "--norm-limit")
            o.normLimit = strtoull(need("--norm-limit"), nullptr, 10);
        else if (a == "--slowcheck")
            o.slowcheck = true;
        else if (a == "--quiet")
            o.quiet = true;
        else if (a == "--moduli")
            only_moduli = true;
        else if (a == "--help" || a == "-h") {
            usage();
            return 2;
        } else if (!a.empty() && a[0] == '-' && a.size() > 1 && a[1] == '-')
            die("unknown option %s", a.c_str());
        else if (!o.path)
            o.path = argv[i];
        else
            die("more than one input file given");
    }
    // ---- moduli self-check ----
    for (int i = 0; i < NPR; ++i) {
        if (!is_prime_u64(PR[i])) die("internal: modulus %" PRIu64 " is not prime", PR[i]);
        if (PR[i] >= ((u64)1 << 61) || PR[i] <= ((u64)1 << 60)) die("internal: modulus out of range");
        if (PR[i] + DELTA[i] != ((u64)1 << 61) || DELTA[i] > DELTA_MAX) die("internal: bad modulus constant");
        for (int j = 0; j < i; ++j)
            if (PR[i] == PR[j]) die("internal: repeated modulus");
    }
    if (only_moduli) {
        printf("moduli: 2^64");
        for (int i = 0; i < NPR; ++i) printf(" %" PRIu64, PR[i]);
        printf("\n");
        return 0;
    }
    if (!o.path) {
        usage();
        return 2;
    }
    if (o.sample < 1) die("--sample must be >= 1");
    if (o.threads <= 0) o.threads = omp_get_max_threads();

    std::vector<std::string> rows = read_matrix(o.path);
    Plan P;
    detect_structure(rows, P);
    const int n = P.n, N = P.N, d = P.d, s = P.s;
    const int en = efun(n), eN = efun(N);

    printf("verify_bordered 1.0\n");
    printf("input: %s  (fnv1a64 of the %d matrix lines: %016" PRIx64 ")\n", o.path, n, fnv1a(rows));
    printf("n = %d  N = %d  e(n) = %d  e(N) = %d\n", n, N, en, eN);
    {
        int eq = 0;
        for (int t = 0; t < d; ++t) eq += (P.etasum[t] != 0);
        printf("structure: d = %d pair types (%d with opposite border entries, %d with equal ones), s = %d single rows\n",
               d, d - eq, eq, s);
        printf("pairs (file rows):");
        for (int t = 0; t < d; ++t) printf(" (%d,%d)%s", P.pairRows[t][0], P.pairRows[t][1], P.etasum[t] ? "=" : "");
        printf("\nsingles (file rows):");
        for (int i = 0; i < s; ++i) printf(" %d", P.singleRows[i]);
        printf("\n");
    }
    // ---- modulus bound: 2^64 p1 p2 p3 > 2 (n! + 2^e(n)) ----
    const Big MP = modulus_product();
    const Big nfact = factorial(n), Nfact = factorial(N);
    {
        Big bound = nfact + Big::pow2(en);
        bound = bound + bound;
        printf("moduli: m0 = 2^64, p1 = %" PRIu64 ", p2 = %" PRIu64 ", p3 = %" PRIu64
               " (primes, deterministic Miller-Rabin)\n",
               PR[0], PR[1], PR[2]);
        printf("bound: product of moduli has %d bits, 2*(n! + 2^e(n)) has %d bits: %s\n", MP.bits(), bound.bits(),
               Big::cmp(MP, bound) > 0 ? "OK" : "TOO SMALL");
        if (Big::cmp(MP, bound) <= 0) die("unsupported: n = %d is too large for the moduli (n <= 55 needed)", n);
    }
    build_plan(P, o);
    MajorFn kern = pick_kernel(P.nch, P.NW);
    if (!kern) die("internal: no kernel for this layout");
    const long double log2terms = d * std::log2((long double)3) + (s - 1);
    printf("layout: inner types k = %d (3^k = %d), outer types = %d, e bits in block/outer = %d/%d, "
           "chunks = %d of <= %d columns, vectors = %d, max |c| = %d\n",
           P.k, P.n3k, P.dout, P.elo, P.ehi, P.nch, P.mcols, P.NV, P.cmax);
    printf("terms: 3^%d * 2^%d = %.6Le (2^%.2Lf); outer blocks = %" PRIu64 ", terms per block = %" PRIu64 "\n", d, s - 1,
           std::pow((long double)2, log2terms), log2terms, P.nmajor, P.termsPerMajor);

    // ---- run ----
    const u64 K = o.sample;
    if (o.offset >= P.nmajor) die("--sample-offset beyond the number of blocks");
    const u64 nsel = (P.nmajor - o.offset + K - 1) / K;
    const bool sampling = (K != 1 || o.offset != 0);
    if (sampling) {
        printf("SAMPLE RUN: every %" PRIu64 "-th outer block starting at %" PRIu64 " (%" PRIu64 " of %" PRIu64
               " blocks); partial sums only, no verdict\n",
               K, o.offset, nsel, P.nmajor);
        if (K % 2 == 0 || K % 3 == 0)
            printf("note: K divisible by 2 or 3 samples the outer states unevenly; prefer K coprime to 6\n");
    }
    int threads = o.threads;
    if ((u64)threads > nsel) threads = (int)nsel;
    if (threads < 1) threads = 1;
    u64 bs = ((u64)1 << 22) / P.termsPerMajor;
    if (bs < 1) bs = 1;
    {
        u64 cap = nsel / ((u64)threads * 16) + 1;
        if (bs > cap) bs = cap;
    }
    const u64 nblocks = (nsel + bs - 1) / bs;
    std::vector<Acc*> accs(threads, nullptr);
    std::atomic<u64> done(0);
    std::atomic<double> lastp(omp_get_wtime());
    double cpu_total = 0;
    const double t0 = omp_get_wtime();
    fflush(stdout);
#pragma omp parallel num_threads(threads) reduction(+ : cpu_total)
    {
        const int tid = omp_get_thread_num();
        Acc* A = new Acc();
        A->init(P);
#pragma omp critical
        accs[tid] = A;
        const double c0 = thread_cpu_seconds();
#pragma omp for schedule(dynamic, 1) nowait
        for (u64 b = 0; b < nblocks; ++b) {
            const u64 lo = b * bs, hi = std::min(nsel, lo + bs);
            for (u64 i = lo; i < hi; ++i) {
                if (A->since + P.termsPerMajor > P.normLimit) A->normalize();
                A->since += P.termsPerMajor;
                kern(P, *A, o.offset + i * K);
            }
            const u64 dn = (done += (hi - lo));
            const double now = omp_get_wtime();
            if (now - lastp.load() >= 60.0) {
#pragma omp critical
                {
                    if (now - lastp.load() >= 60.0) {
                        lastp.store(now);
                        const double el = now - t0, frac = (double)dn / (double)nsel;
                        fprintf(stderr, "progress: %.3f%% of blocks, elapsed %.0f s, remaining about %.0f s\n",
                                100.0 * frac, el, el * (1.0 - frac) / frac);
                        fflush(stderr);
                    }
                }
            }
        }
        A->normalize();
        cpu_total += thread_cpu_seconds() - c0;
    }
    const double wall = omp_get_wtime() - t0;
    Res fast;
    u64 errors = finalize(P, accs, fast);
    for (Acc* a : accs) delete a;
    const double nterms = (double)fast.terms;
    printf("stats: terms evaluated = %" PRIu64 ", zero-free = %" PRIu64 " (%.4f%%), one-zero = %" PRIu64
           " (%.4f%%), internal errors = %" PRIu64 "\n",
           fast.terms, fast.n0, 100.0 * (double)fast.n0 / nterms, fast.n1, 100.0 * (double)fast.n1 / nterms, errors);
    printf("paths: zero-free terms with g != 0 that took the slow mod-2^64 path (W*g*prod c not divisible by 64): %" PRIu64 "\n",
           fast.nfb);
    printf("time: threads = %d, wall = %.3f s, cpu = %.3f s, ns per term: %.4f cpu (thread time), %.4f wall\n", threads,
           wall, cpu_total, 1e9 * cpu_total / nterms, 1e9 * wall / nterms);
    if (sampling) {
        const double scale = (double)P.nmajor / (double)nsel;
        printf("projection: full run = %.6Le terms: about %.1f cpu-minutes, i.e. %.1f min wall on %d thread(s), "
               "%.1f min on 4 threads (if scaling is linear)\n",
               std::pow((long double)2, log2terms), cpu_total * scale / 60.0, wall * scale / 60.0, threads,
               cpu_total * scale / 60.0 / 4.0);
    }
    int rc_slow = 0;
    if (o.slowcheck) {
        const double ts0 = omp_get_wtime();
        std::vector<Res> part(threads);
#pragma omp parallel num_threads(threads)
        {
            Res& r = part[omp_get_thread_num()];
            for (int m = 0; m < 4; ++m) r.v[m].assign(N, 0);
#pragma omp for schedule(dynamic, 1) nowait
            for (u64 i = 0; i < nsel; ++i) major_slow(P, r, o.offset + i * K);
        }
        Res slow;
        for (int m = 0; m < 4; ++m) slow.v[m].assign(N, 0);
        for (auto& r : part) {
            slow.n0 += r.n0;
            slow.n1 += r.n1;
            slow.terms += r.terms;
            slow.M[0] += r.M[0];
            for (int j = 0; j < N; ++j) slow.v[0][j] += r.v[0][j];
            for (int m = 1; m < 4; ++m) {
                slow.M[m] = addmod(slow.M[m], r.M[m], PR[m - 1]);
                for (int j = 0; j < N; ++j) slow.v[m][j] = addmod(slow.v[m][j], r.v[m][j], PR[m - 1]);
            }
        }
        u64 mism = 0;
        if (slow.n0 != fast.n0 || slow.n1 != fast.n1 || slow.terms != fast.terms) ++mism;
        for (int m = 0; m < 4; ++m) {
            if (slow.M[m] != fast.M[m]) ++mism;
            for (int j = 0; j < N; ++j)
                if (slow.v[m][j] != fast.v[m][j]) ++mism;
        }
        printf("slowcheck: naive kernel on the same %" PRIu64 " terms (%" PRIu64 " zero-free, %" PRIu64
               " one-zero) in %.1f s: %s (%" PRIu64 " differing values of %d)\n",
               slow.terms, slow.n0, slow.n1, omp_get_wtime() - ts0, mism ? "MISMATCH" : "OK", mism, 4 * (N + 1) + 1);
        if (mism) rc_slow = 4;
    }
    if (errors) {
        printf("RESULT: INTERNAL ERROR (%" PRIu64 " consistency failures)\n", errors);
        return 4;
    }
    if (sampling) {
        printf("RESULT: none (sample run)%s\n", rc_slow ? " - SLOWCHECK MISMATCH" : "");
        return rc_slow ? 4 : 3;
    }

    // ---- per(A) = x per(M) + sum_j eps_j v_j ----
    u64 perA[4];
    perA[0] = (P.xc > 0 ? fast.M[0] : 0 - fast.M[0]);
    for (int j = 0; j < N; ++j) perA[0] += (P.eps[j] > 0 ? fast.v[0][j] : 0 - fast.v[0][j]);
    for (int m = 1; m < 4; ++m) {
        const u64 p = PR[m - 1];
        u64 acc = (P.xc > 0 ? fast.M[m] : submod(0, fast.M[m], p));
        for (int j = 0; j < N; ++j) acc = (P.eps[j] > 0 ? addmod(acc, fast.v[m][j], p) : submod(acc, fast.v[m][j], p));
        perA[m] = acc;
    }
    printf("residues are listed modulo 2^64, p1, p2, p3\n");
    printf("residues perM : %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", fast.M[0], fast.M[1], fast.M[2], fast.M[3]);
    if (!o.quiet)
        for (int j = 0; j < N; ++j)
            printf("residues v[%d] : %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", j + 1, fast.v[0][j], fast.v[1][j],
                   fast.v[2][j], fast.v[3][j]);
    printf("residues perA : %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", perA[0], perA[1], perA[2], perA[3]);
    u64 tp[4], tm[4];
    tp[0] = en < 64 ? ((u64)1 << en) : 0;
    tm[0] = 0 - tp[0];
    for (int m = 1; m < 4; ++m) {
        tp[m] = powmod(2, (u64)en, PR[m - 1]);
        tm[m] = submod(0, tp[m], PR[m - 1]);
    }
    printf("residues +2^%d : %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", en, tp[0], tp[1], tp[2], tp[3]);
    printf("residues -2^%d : %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", en, tm[0], tm[1], tm[2], tm[3]);
    bool isp = true, ism = true;
    for (int m = 0; m < 4; ++m) {
        if (perA[m] != tp[m]) isp = false;
        if (perA[m] != tm[m]) ism = false;
    }

    // ---- exact values by Chinese remaindering (report + sanity checks; the verdict uses the residues) ----
    u64 sanity = 0;
    auto check_value = [&](const char* name, const u64 r[4], const Big& bound, int e2, SBig& val) {
        val = crt_signed(r);
        if (!residues_match(val, r)) {
            printf("sanity FAILED: CRT of %s does not reproduce its residues\n", name);
            ++sanity;
        }
        if (Big::cmp(val.mag, bound) > 0) {
            printf("sanity FAILED: |%s| exceeds the factorial bound\n", name);
            ++sanity;
        }
        if (!val.mag.zero() && val.mag.trailing_zeros() < e2) {
            printf("sanity FAILED: %s is not divisible by 2^%d\n", name, e2);
            ++sanity;
        }
    };
    SBig vM, vA;
    check_value("per(M)", fast.M, Nfact, eN, vM);
    std::vector<SBig> vv(N);
    for (int j = 0; j < N; ++j) {
        u64 r[4] = {fast.v[0][j], fast.v[1][j], fast.v[2][j], fast.v[3][j]};
        std::string nm = "v[" + std::to_string(j + 1) + "]";
        check_value(nm.c_str(), r, Nfact, eN, vv[j]);
    }
    check_value("per(A)", perA, nfact, en, vA);
    auto shr = [&](const SBig& v, int e2) {
        SBig r;
        r.neg = v.neg;
        r.mag = v.mag.shr(e2);
        return r;
    };
    printf("exact per(M) = %s = 2^%d * %s\n", vM.dec().c_str(), eN, shr(vM, eN).dec().c_str());
    if (!o.quiet) {
        printf("exact y[0] = per(M)/2^%d = %s   (border corner x = %+d)\n", eN, shr(vM, eN).dec().c_str(), P.xc);
        for (int j = 0; j < N; ++j)
            printf("exact y[%d] = v[%d]/2^%d = %s   (eps = %+d)\n", j + 1, j + 1, eN, shr(vv[j], eN).dec().c_str(), P.eps[j]);
    }
    printf("exact per(A) = %s = 2^%d * %s\n", vA.dec().c_str(), en, shr(vA, en).dec().c_str());
    printf("exact signed sum x*y[0] + sum_j eps_j*y[j] = per(A)/2^%d = %s\n", eN, shr(vA, eN).dec().c_str());
    printf("sanity: |per(M)|, |v_j| <= N!, |per(A)| <= n!, divisibility by 2^e(N) resp. 2^e(n), CRT round trip: %s\n",
           sanity ? "FAILED" : "OK");
    if (sanity || rc_slow) {
        printf("RESULT: INTERNAL ERROR (%s)\n", sanity ? "sanity checks failed" : "slowcheck mismatch");
        return 4;
    }
    if (isp || ism) {
        printf("RESULT: per(A) = %c2^%d  -- all four residues match; |per(A)| = 2^e(n) (PASS)\n", isp ? '+' : '-', en);
        return 0;
    }
    printf("RESULT: per(A) is NOT +-2^%d (FAIL)\n", en);
    return 1;
}
