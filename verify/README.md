# verify_bordered: independent exact check of a bordered sign matrix

Kräuter's conjecture (Minc's list, no. 36) for order n asks for an n x n matrix A with entries +1/-1 and
|per(A)| = 2^e(n), e(n) = n - floor(log2(n+1)). For n = 49 that is |per(A)| = 2^44.

`verify_bordered` decides, for one given matrix, whether per(A) is +2^e(n), -2^e(n) or neither. It was written
from the mathematical specification only; it shares no code and no data with the program that searched for the
matrix. Nothing outside this directory was read while writing it.

Files

| file | purpose |
|---|---|
| `verify_bordered.cpp` | the verifier (C++17, AVX2, OpenMP) |
| `ref_perm.cpp` | test oracle: Ryser's formula on the full matrix, and expansion over all permutations |
| `run_tests.py`, `testlib.py` | test driver |
| `gen_random.py` | writes a random bordered matrix (for timing runs) |

## Build and use

    g++ -O3 -march=native -fopenmp -std=c++17 -o verify_bordered verify_bordered.cpp
    ./verify_bordered [--threads T] matrix.txt

Needs x86-64 with AVX2 and a compiler with `unsigned __int128` (built and tested with g++ 13.3 only). Building
takes about 20 s.

Input: a text file with n lines of n characters `+` or `-`. Other lines (header, blank lines) are ignored; CR/LF
and surrounding blanks are tolerated. A line made of `+`/`-` whose length is not n is ignored with a warning.

Exit code: **0** only if per(A) = +2^e(n) or -2^e(n); 1 if it is neither; 2 for bad input, a structure the
method cannot handle, or bad usage; 3 for a `--sample` run (no verdict); 4 if an internal consistency check
failed.

Options

    --threads T        OpenMP threads (default: all cores)
    --sample K         timing run: only every K-th outer block; prints ns per term and a projected full run
                       time; no verdict, exit code 3. Use a K that is not divisible by 2 or 3.
    --sample-offset O  first block of a sample run
    --slowcheck        evaluate the same blocks again with a naive scalar kernel and compare all residues
    --inner k          number of inner types, 0..7 (default 5)
    --elo-bits b       single-row signs handled inside one block, 0..16 (default 8)
    --chunk-cols m     cap on the columns per product chunk (testing)
    --norm-limit L     reduce the lazy 128-bit accumulators at least every L terms (testing)
    --quiet            omit the v_j residue table and the y_j list
    --moduli           print the moduli and exit

For the production matrix:

    ./verify_bordered --threads 4 --sample 10007 final49.txt      # a second or two: timing and projection
    ./verify_bordered --threads 4 final49.txt > final49.verify.log # the real run; progress goes to stderr
    echo $?                                                        # 0 = |per(A)| = 2^44

A progress line (percentage, elapsed, remaining) is written to stderr at most once a minute. There is no
checkpoint: an interrupted run has to be started again.

## What the output contains

* the detected structure: which file rows form the d pairs, which are the s single rows, how many pairs have
  equal border entries;
* `residues perM`, `residues v[j]` (j = 1..N), `residues perA`: each modulo 2^64, p1, p2, p3 in that order, and
  the residues of +2^e(n) and -2^e(n) for comparison;
* `exact per(M)`, `exact y[0] = per(M)/2^e(N)`, `exact y[j] = v[j]/2^e(N)`, `exact per(A)` and the signed sum
  x*y[0] + sum_j eps_j*y[j]: integers rebuilt from the residues by Chinese remaindering. The y values can be
  compared directly with the y vector of the search program (same meaning: y_j = v_j / 2^e(N), v_j = permanent
  of M with column j replaced by the border column);
* `sanity`: every rebuilt value satisfies |per(M)|, |v_j| <= N!, |per(A)| <= n!, and is divisible by 2^e(N)
  resp. 2^e(n) (Kräuter-Seifter). A wrong residue anywhere would break this with overwhelming probability, so
  for a real n = 49 run this line is an end-to-end plausibility check of all 49 partial permanents;
* `RESULT:` the verdict.

The verdict uses only the residues: per(A) = T holds if and only if per(A) and T agree modulo 2^64, p1, p2 and
p3, because |per(A)| <= n!, |T| = 2^e(n), and 2^64 * p1 * p2 * p3 > 2 * (n! + 2^e(n)). The program checks that
inequality with exact integer arithmetic (247 bits against 210 bits for n = 49) and refuses n > 55.

Moduli: 2^64 and

    p1 = 2305843009213693951 = 2^61 - 1
    p2 = 2305843009213693921 = 2^61 - 31
    p3 = 2305843009213693907 = 2^61 - 45

the three largest primes below 2^61. Primality is checked by the program at start (deterministic Miller-Rabin
for 64-bit integers) and by the test script (own Miller-Rabin, sympy, gmpy2).

## Method

Write N = n - 1, M = A without its last row and column, eta = last column, eps = last row, x = corner entry.
The program groups identical rows of M itself (no row order is assumed) and stops with an error if a group has
more than two rows, if N is odd, or if the number s of single rows is zero or odd. Let R_1..R_d be the rows
that occur twice and S_1..S_s the single rows. For z in {-1,0,1}^d and e in {+-1}^s with e_1 = +1 put

    c_l(z,e) = sum_t z_t R_t[l] + (1/2) sum_i e_i S_i[l]              (an integer, |c_l| <= d + s/2 = N/2)
    W(z,e)   = (prod_i e_i) * (-2)^(number of t with z_t = 0)
    g(z,e)   = sum_i eta_i e_i + sum_t (eta_t + eta_t') z_t           (eta_t, eta_t' = border entries of pair t)

Then (Glynn's formula with doubled rows, and its derivative with respect to one entry)

    per(M) = 2 * sum_{z,e} W *     prod_l c_l
    v_j    =     sum_{z,e} W * g * prod_{l != j} c_l   =  per(M with column j replaced by eta)
    per(A) = x * per(M) + sum_j eps_j * v_j

A pair with opposite border entries drops out of g; a pair with equal entries contributes 2*eta_t*z_t. Both
cases are handled. A term with two or more zero columns contributes nothing, a term with one zero column c_j0
contributes only to v_j0, and only zero-free terms contribute to per(M) and to all v_j.

One pass over all 3^d * 2^(s-1) terms:

1. The types are split into `outer` ones and k `inner` ones (default k = 5; pairs with equal border entries are
   made outer when possible). An outer block fixes the outer z and the signs of all but 8 single rows; inside a
   block the remaining 2^8 sign patterns are stepped through with a table. For each such outer state the base
   vector h (int8, one byte per column) is fixed and the column vector is c = h + tab[x], x in [0, 3^k).
2. Precomputed bitsets B[l][a] = { x : tab[x][l] = a } are combined over the columns into `one` (at least one
   zero column) and `two` (at least two). For k = 5 a bitset is one 256-bit register, the whole table is 20 kB.
3. Each inner state with at most one zero is then evaluated: |c_l| are multiplied eight at a time with AVX2
   (16-, 32- and 64-bit products), two such lanes make a chunk product, and the chunks are multiplied modulo each
   prime and modulo 2^64. No multi-precision arithmetic is used anywhere in the pass.
4. A one-zero term is added to the accumulator of its column. A zero-free term adds 2*W*prod c to per(M) and
   U = W*g*prod c to a table entry T[j][c_j] for every column j; at the end v_j gets sum_a T[j][a] / a.
   Modulo a prime that is a multiplication by the inverse of a. Modulo 2^64 the table holds U/2^6 (taken from
   U modulo 2^128), and v_j gets T[j][a] * 2^(6-k) / odd for a = +-2^k * odd, an exact division, so the inverse
   of the odd part modulo 2^64 may be used; the rare terms where 2^6 does not divide U are added to all v_j
   directly with prefix and suffix products instead (the `paths:` line counts them).

Bounds the arithmetic relies on, all checked when the layout is planned (the program refuses otherwise):

* |c_l| <= N/2 (24 for n = 49), stored in int8; the lane products are valid for any int8 input.
* A chunk has m columns with 45 * (N/2)^m <= 3 * 2^59 (m = 12 and four chunks for n = 49; 24^12 is 95 % of the
  limit). Modulo p = 2^61 - delta a product is reduced by a*b = lo61 + 2^61*hi = lo61 + delta*hi. With a < 2^63
  and b a chunk product, a*b < 2^124, hi fits in 64 bits and the result is again below 2^63.
* The multipliers |g| * 2^(zeros of z) must be below 2^40 (they are below 2^19 for n = 49); sums are kept in
  128-bit integers and reduced before they can overflow (never needed during an n = 49 run, forced in tests
  with `--norm-limit`).

Per survivor the kernel also re-counts the zero columns and compares with what the bitsets said; any
disagreement is reported as `internal errors` and gives exit code 4.

## Tests

    python run_tests.py build moduli ref small match format mid rook rookb prod extreme

(any Python 3 with numpy; sympy and gmpy2 are used for the primality check if present). Every stage runs in
under two minutes on two threads. `mid29` and `rook39` are optional, slower stages. All stages pass with the
delivered source. Ground truth never comes from the verifier's own method, except where stated.

| stage | what is compared | result |
|---|---|---|
| `moduli` | primality of p1, p2, p3 (three ways), they are the three largest primes below 2^61, modulus bound for n <= 55 | pass |
| `ref` | the oracle itself: Ryser = expansion over all permutations for 38 random matrices, n = 1..10; n! for all-ones | pass |
| `small` | 114 random bordered matrices, n = 9, 11, 13, 15, 17, 19, every shape (d, s) with s >= 2, pairs with opposite and with equal border entries, shuffled rows; 1005 verifier runs with 10 option sets (inner tables of 1 to 2187 states, 1 to 6 chunks, 1 and 2 threads). Compared with Ryser on the full matrix: per(A), per(M) and every v_j, as residues and as exact integers | pass |
| `match` | 53 matrices with per(A) exactly +2^e(n) (29) or -2^e(n) (24), n = 9..19, found by brute force over the border row using reference permanents only and confirmed by Ryser on the full matrix: verifier exits 0 with the right sign. Negative test: 318 single-entry flips of them; 308 have a permanent that is not +-2^e(n) and are rejected with exit 1, 10 still have +-2^e(n) (the reference agrees) | pass |
| `format` | header lines, CR/LF, blanks; 4 malformed files; rows in groups of three, n even, no single row: clear error, exit 2; sample run exits 3 | pass |
| `mid`, `mid29` | 10 random matrices n = 21, 23, 25, 27, 29 against Ryser on the full matrix, each with 5 layouts including the 4-chunk, 2-vector layout used for n = 49 | pass |
| `rook`, `rookb`, `rook39` | closed form: M = J - 2*(disjoint rectangles), any border, permanent from rook polynomials. The closed form is first checked against Ryser (48 matrices, n = 9..21); then the verifier against the closed form for n = 29, 33, 35, 37, 39 (9 matrices, permanents of 95 to 143 bits, up to 7.7e8 terms, 40 to 53 % of them zero-free) | pass |
| `prod` | n = 49, random matrices, d = 10..14: fast kernel against the naive scalar kernel of `--slowcheck` on sampled blocks, 8 runs, 3 to 11 million terms each; all 197 values (4 residues of per(M) and of 48 v_j, and the counts) agree | pass |
| `extreme` | n = 49, mostly-ones matrices, the one block containing the term with all signs +, where every column sum is 22..24 and all terms are zero-free: fast kernel against naive kernel, 6 runs | pass |

What was not tested

* No complete n = 49 run was made: it needs about two CPU-hours, and the test machine allowed two threads and
  two minutes per run. No independent value of a 49 x 49 permanent of this kind is available either. For
  n = 49 the evidence is: the identities above; the agreement with independent values up to n = 29 (random)
  and n = 39 (structured); the agreement of the fast kernel with the naive kernel on sampled and on extreme
  blocks at n = 49 (this checks the kernel, not the formula, and the naive kernel shares the term enumeration
  and the structure detection with the fast one); and the bounds listed above. The first full n = 49 run will
  additionally show the `sanity` line.
* The largest sizes compared with a value that does not depend on the verifier: n = 29 (Ryser), n = 39 (closed
  form). 41 <= n <= 47 were not run.
* Runs with 4 threads, and runs longer than two minutes (the once-a-minute progress line was seen once, in a
  110 s run with an earlier build).
* n = 51, 53, 55 are accepted by the program but were never run.

## Speed

Measured on the test machine (4 vCPU Xeon at 2.1 GHz, shared with other jobs, load average 7 to 9 during all
measurements, so the numbers scatter and wall-clock time was several times the CPU time). Thread CPU time per
term, one random 49 x 49 bordered matrix per shape, `--sample 5003` (about 9e8 to 1.6e9 terms per run), sixteen
runs each, half with 1 thread and half with 2:

| shape | terms | survivors (zero-free / one-zero) | ns per term (CPU) | CPU time, full run | 4 idle cores |
|---|---|---|---|---|---|
| d = 12, s = 24 | 4.46e12 | 0.61 % / 3.24 % | 1.26 .. 1.91, median 1.50 | about 111 min | about 28 min |
| d = 10, s = 28 | 7.93e12 | 0.48 % / 2.70 % | 1.17 .. 1.70, median 1.36 | about 179 min | about 45 min |
| d = 13, s = 22 | 3.34e12 | 0.43 % / 2.53 % | 0.92 .. 1.31, median 1.11 | about 62 min | about 15 min |

The last two columns are the median times the number of terms. The 4-core figures assume four otherwise idle
cores and linear scaling; neither could be measured here (two threads at most, on a busy machine, where the
wall-clock time of these runs was about three times their CPU time per thread).

The cost depends on the matrix through the fraction of survivors. A build with the survivor loops removed ran
at about 0.2 ns per term (an earlier version of the kernel), so nearly all the time goes into the 3 to 4 % of
terms that survive. Mostly-ones matrices are far slower: 40 to 53 % of their terms are zero-free and the
structured test runs took 21 to 28 ns per term. Use `--sample 10007` on the actual matrix before the real run.

## Limits

* Structure: N = n - 1 even, identical rows of M in groups of at most 2, an even number s >= 2 of single rows.
* n <= 55, odd (the product of the moduli must exceed 2*(n! + 2^e(n))). Tested up to n = 49 only as described
  above.
* Column sums: the int8 layout and the lane products are valid up to |c| = 127; the largest |c| that can occur
  is N/2, which is 24 for n = 49 and 27 for n = 55. At most 6 product chunks, which covers every n <= 55.
* One pass, no checkpoint or restart, no shard-and-merge mode.
* x86-64 with AVX2 only.
* The four residues are computed by one program run on one machine; a second run (other `--inner`, other thread
  count) is an inexpensive repeat, since the tests require all layouts to give identical residues.
