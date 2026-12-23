# A 49 × 49 sign matrix with permanent 2^44

`data/A49.txt` is a 49 × 49 matrix with entries +1/−1 whose permanent is

    per(A) = 2^44 = 17592186044416.

For an n × n matrix with entries ±1 the permanent is divisible by 2^e(n), e(n) = n − ⌊log₂(n+1)⌋
(Kräuter and Seifter, 1983). Kräuter conjectured that 2^e(n) is the least positive value (Conjecture 36 in
Minc's list of permanent problems). Since e(49) = 44, this matrix settles the conjecture for the single order n = 49.
It says nothing about other orders.

Status of this claim: checked by an independent program (below). No priority is claimed; see `PROVENANCE.md`.

## Files

| file | content |
|---|---|
| `data/A49.txt` | the matrix, 49 lines of 49 characters `+`/`-` |
| `data/min49.txt` | the same matrix as `n permanent` followed by rows of `1`/`-1` (the format used for orders 1–35 in OpenProblemsInNLA, problem AC-11) |
| `data/min49_cofactors.txt` | `scale 2^43`, then c_j = per(first 48 rows without column j)/2^43 for j = 1..49; scale · Σ_j A[49][j]·c_j = 2^44 |
| `data/core48_d16_s16.txt`, `data/core48_kb.txt` | the 48 × 48 core M: as produced by `tools/gen_core.py`, and in the input format of the search program |
| `verify/` | independent verifier `verify_bordered.cpp`, its test oracle and tests, its own README |
| `search/kb.cpp` | the program that found the matrix |
| `tools/` | core generator, GF(2) parity check, format converter, comparison of two pass runs |
| `logs/` | full output of the verifier and of the search |
| `SHA256SUMS`, `claims.json`, `reproduce.sh` | checksums, machine-readable claim, one-command re-verification |

## Structure of the matrix

A = [[M, η], [ε, x]] with M of order 48, η a column, ε a row and x = A[49][49].

- Rows 2t−1 and 2t (t = 1..16) agree in the first 48 columns and have +1, −1 in the last column.
- Rows 33..48 are sixteen further rows ("single rows"); row 49 is the border row (ε, x).
- The 32 distinct rows of M are rows of the Paley Hadamard matrix of order 48 (q = 47), with columns permuted,
  rows and columns sign-changed, and four entries flipped in four different single rows
  (`python3 tools/gen_core.py 48 16 4 4816` regenerates `data/core48_d16_s16.txt`).
- All 49 rows of A are distinct, and so are all 49 columns.

## How it was found

1. Expanding along the last row and then the last column,
   per(A) = x·per(M) + Σ_j ε_j v_j, with v_j = Σ_i η_i C_ij and C_ij = per(M without row i and column j).
   The two rows of a pair have the same C_ij and opposite η, so only the single rows contribute to v_j.
2. Write R_1..R_16 for the pair rows and S_1..S_16 for the single rows. For z ∈ {−1,0,1}^16 and e ∈ {±1}^16 with
   e_1 = +1 let c_l = Σ_t z_t R_t[l] + ½ Σ_i e_i S_i[l] (an integer) and W = (Π_i e_i)·Π_t w(z_t), w(±1) = 1,
   w(0) = −2. Glynn's formula with the doubled rows collapsed gives
   per(M) = 2 Σ W Π_l c_l and C_ij = Σ W e_i Π_{l≠j} c_l for a single row i.
   A term with two or more zero values among c_1..c_48 contributes nothing, and such terms are 97.4% of the
   3^16 · 2^15 ≈ 1.41 · 10^12 terms; they are skipped with a bitset test. One pass took 11 minutes on 4 cores.
3. per(M) and every v_j are permanents of 48 × 48 sign matrices, hence multiples of 2^43. With
   y = (per(M), v_1, …, v_48)/2^43, per(A) = 2^44 exactly when x·y_0 + Σ_j ε_j y_j = ±2. For each choice of η on
   the single rows (2^15 candidates, tried in order of increasing Euclidean norm of y) the signs (x, ε) are sought by
   a meet-in-the-middle search over two sorted lists of 2^24 partial sums. The 61st candidate gave a solution
   (4 seconds on 4 cores).
4. Why the core is nearly orthogonal: the expected number of solutions per candidate is about 2^48.7/‖y‖₂, so small
   cofactors matter. A first attempt used a core with 10 pairs and 28 single rows, all random: the median of ‖y‖₂ over
   the candidates was 3.4 · 10^19, the estimate was about 4 · 10^4 candidates, and 9,856 were tried without success.
   For the near-Hadamard core (16 pairs, 16 single rows) the median was 7 · 10^16 and the estimate 117 candidates.
   An exact Hadamard core does not work in small cases (every y_j is then divisible by 3), which is why a few entries
   are flipped.

## Verification

- **Independent program.** `verify/verify_bordered.cpp` was written from the formulas above only, without access to
  the search program or its data. It reads the matrix file, detects the pairs and single rows itself, recomputes
  per(M) and all v_j in one pass, and evaluates per(A) modulo 2^64 and modulo the primes 2^61−1, 2^61−31 and 2^61−45.
  The product of the moduli has 247 bits and 2·(49! + 2^44) has 210 bits, so the four residues determine the integer.
  Result: `per(A) = +2^44` in each of three complete runs, 6 to 8 minutes on 4 cores (`logs/verify_bordered.A49.log` is the last one).
- **Agreement of intermediate values.** The exact integers per(M) and y_0, …, y_48 printed by the verifier equal
  those computed by the search program (which works modulo 2^128).
- **Two kernels of the search program.** The pass was repeated in full with the program's plainest kernel
  (`KB_V1=1`); per(M) and all 768 single-row cofactor sums are identical to those of the run that produced the
  matrix (`logs/kernel_crosscheck.txt`).
- **Parity by a different principle.** per(A)/2^44 is congruent mod 2 to r_2(B) + r_18(B), where B marks the −1
  entries of A and r_k are rook numbers; modulo 2 these are coefficients of det(I + xBBᵀ) over GF(2).
  `tools/par2.py` gives the value 1 (odd), as it must be.
- **The formulas.** The identities in steps 1 and 2 were compared with definition-level permanents on 580 random
  instances (orders up to 13), with no mismatch.
- **Small orders end to end.** The search program's output was confirmed by an exact permanent of the full matrix
  for n = 17, 19, 21, 23; the verifier agrees with Ryser's formula on the full matrix up to n = 29 and with a closed
  form up to n = 39 (see `verify/README.md`).

What has not been done: a computation of the full 49 × 49 permanent that ignores the repeated-row structure
(about 2^48 Glynn terms). The verifier is a separate implementation, but it relies
on the same two identities as the search.

## Reproduce

Re-verify the matrix (x86-64 with AVX2, g++, OpenMP; 25 to 35 core-minutes):

```bash
./reproduce.sh
```

Re-run the search (as written it needs AVX-512 with VBMI; the pass is about 45 core-minutes):

```bash
g++ -O3 -march=native -fopenmp -o kb search/kb.cpp
mkdir run && cp data/core48_kb.txt run/M.txt
./kb pass run
OMP_NUM_THREADS=1 ./kb search run 600
python3 tools/convert.py same run/hit.txt data/A49.txt
```

With one thread the search stops at candidate 60 and writes the same matrix to `run/hit.txt`.

## License

MIT, see `LICENSE`. It covers the programs, the data files and the text in this repository.

## References

- A. R. Kräuter and N. Seifter, On some questions concerning permanents of (1, −1)-matrices, Israel J. Math. 45 (1983), 53–62.
- H. Minc, Theory of permanents 1982–1985, Linear and Multilinear Algebra 21 (1987), 109–148 (Conjecture 36).
- I. M. Wanless, Permanents of matrices of signed ones, Linear and Multilinear Algebra 53 (2005), 427–433 (orders up to 20).
- M. J. Colbrook, Exact finite cases of two sign-matrix permanent problems, OpenProblemsInNLA, problem AC-11 (2026) (orders up to 35).
- Y. Lavi, Minc's list, Conjecture 36, https://yair-lavi.com/mincs-list/conjecture-36/ (orders 36 to 48 reported; first open order 49 when read on 22 December 2026).
- D. G. Glynn, The permanent of a square matrix, European J. Combin. 31 (2010), 1887–1891.
