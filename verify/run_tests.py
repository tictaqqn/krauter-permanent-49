#!/usr/bin/env python3
"""Test driver for verify_bordered.

    python run_tests.py STAGE [STAGE ...]        stages: build moduli ref small match format mid rook rookb prod extreme | all (= those) | mid29 rook39 (optional, slower)

Every stage stays below two minutes and uses at most two threads.
Ground truth is always independent of the verifier's method:
  * ref_perm: Ryser's formula on the FULL n x n matrix (and, for n <= 10, the expansion over all permutations),
  * for the 'rook' stage: per(J - 2B) = sum_k (-2)^k r_k(B) (n-k)! for boards B made of disjoint rectangles,
  * for the 'prod' stage (n = 49, where no reference permanent is affordable): the verifier's own naive scalar
    kernel on the same sampled terms (this checks the fast kernel only, not the formula).
"""
import math
import os
import random
import subprocess
import sys
import time

from testlib import (HERE, MAX_THREADS, REF, TMP, VERIFY, check_against_reference, crt, e_of, gen_bordered, moduli,
                     ref_perms, replaced_column, run_verify, to_text, write_matrix)

COUNT = {"runs": 0, "matrices": 0, "zero_free": 0, "one_zero": 0, "slow64": 0}


def classify(A):
    """Expected structure (d, s) or None if the verifier must refuse the matrix."""
    n = len(A)
    N = n - 1
    if n < 3 or N % 2:
        return None
    groups = {}
    for i in range(N):
        groups.setdefault(tuple(A[i][:N]), []).append(i)
    if any(len(g) > 2 for g in groups.values()):
        return None
    d = sum(1 for g in groups.values() if len(g) == 2)
    s = sum(1 for g in groups.values() if len(g) == 1)
    if s == 0 or s % 2:
        return None
    return d, s


def verify_and_check(A, name, mods, variants, ref_full=None, check_parts=True, threads=1):
    """Run the verifier with several option sets; every run must agree with the reference permanents."""
    path = write_matrix(A, name)
    COUNT["matrices"] += 1
    expect = classify(A)
    first = None
    for extra in variants:
        r = run_verify(path, threads=threads, extra=extra)
        COUNT["runs"] += 1
        if expect is None:
            assert r.rc == 2 and "structure" in r.err, (name, extra, r.rc, r.err)
            continue
        assert (r.d, r.s) == expect, (name, extra, r.d, r.s, expect)
        if "--slowcheck" in extra:
            assert "slowcheck" in r.out and ": OK" in [l for l in r.out.splitlines() if l.startswith("slowcheck")][0], r.out
        try:
            ref_full = check_against_reference(A, r, mods, ref_full=ref_full, check_parts=(check_parts and first is None),
                                               threads=threads)
        except AssertionError:
            print("FAILED on", path, "options", extra)
            print(r.out[-1500:], r.err[-500:])
            raise
        COUNT["zero_free"] += r.n0
        COUNT["one_zero"] += r.n1
        COUNT["slow64"] += r.nfb
        if first is None:
            first = r
        else:  # all variants must print identical residues
            assert r.res == first.res, (name, extra)
            assert (r.n0, r.n1, r.terms) == (first.n0, first.n1, first.terms), (name, extra)
    return ref_full, first


def stage_build():
    cxx = ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-Wall", "-Wextra"]
    subprocess.run(cxx + ["-o", VERIFY, os.path.join(HERE, "verify_bordered.cpp")], check=True)
    subprocess.run(["g++", "-O2", "-fopenmp", "-std=c++17", "-Wall", "-Wextra", "-o", REF, os.path.join(HERE, "ref_perm.cpp")],
                   check=True)
    print("build: OK")


def miller_rabin(n):
    """Deterministic for n < 3.3e24 with the first 12 primes as bases."""
    small = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    if n < 2:
        return False
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def stage_moduli():
    mods = moduli()
    assert mods[0] == 2 ** 64 and len(mods) == 4 and len(set(mods)) == 4
    for p in mods[1:]:
        assert 2 ** 60 < p < 2 ** 61 and miller_rabin(p), p
        try:
            import sympy
            assert sympy.isprime(p), p
            assert sympy.nextprime(p) > 2 ** 61 or sympy.nextprime(p) in mods  # "just below 2^61"
        except ImportError:
            print("  (sympy not available: Miller-Rabin only)")
        try:
            import gmpy2
            assert gmpy2.is_prime(p, 50), p
        except ImportError:
            pass
    prod = math.prod(mods)
    for n in (9, 19, 27, 41, 49, 55):
        assert prod > 2 * (math.factorial(n) + 2 ** e_of(n)), n
    assert not prod > 2 * (math.factorial(56) + 2 ** e_of(56))
    assert e_of(49) == 44 and e_of(48) == 43 and e_of(9) == 6 and e_of(15) == 11
    print("moduli: 2^64 and primes", mods[1:], "= 2^61 - %s;" % [2 ** 61 - p for p in mods[1:]],
          "product has %d bits > 2*(49!+2^44) with %d bits: OK" % (prod.bit_length(), (2 * (math.factorial(49) + 2 ** 44)).bit_length()))


def stage_ref():
    """The oracle itself: Ryser against the expansion over all permutations, plus known values."""
    rng = random.Random(2024)
    mats = []
    for n in range(1, 11):
        for _ in range(4 if n < 10 else 2):
            mats.append([[rng.choice((-1, 1)) for _ in range(n)] for _ in range(n)])
    a = ref_perms(mats)
    b = ref_perms(mats, expand=True)
    assert a == b, "Ryser != expansion"
    for n in (1, 5, 12, 20, 25):  # all-ones matrix: n!
        J = [[1] * n for _ in range(n)]
        assert ref_perms([J], threads=2)[0] == math.factorial(n)
        Jm = [[-1] * n for _ in range(n)]
        assert ref_perms([Jm], threads=1)[0] == (-1) ** n * math.factorial(n)
    # threads must not change the value
    A = [[rng.choice((-1, 1)) for _ in range(18)] for _ in range(18)]
    assert ref_perms([A], threads=1) == ref_perms([A], threads=2)
    print("ref: Ryser == permutation expansion on %d random matrices (n = 1..10), n! checks OK" % len(mats))


def variants_for(N):
    """Option sets: default, tiny/odd inner tables, 3..6 product chunks (4 chunks in 2 vectors is the n = 49 layout)."""
    c3, c4, c6 = -(-N // 3), -(-N // 4), -(-N // 6)
    return [
        [],
        ["--slowcheck"],
        ["--inner", "0"],
        ["--inner", "1", "--elo-bits", "0"],
        ["--inner", "2", "--elo-bits", "1", "--chunk-cols", str(c4)],
        ["--chunk-cols", str(c6), "--slowcheck"],
        ["--inner", "3", "--elo-bits", "2", "--chunk-cols", str(c3), "--threads", "2"],
        ["--inner", "6", "--chunk-cols", str(c4)],
        ["--inner", "7", "--elo-bits", "3"],
        ["--inner", "2", "--elo-bits", "2", "--norm-limit", "1", "--threads", "2"],
    ]


def shapes(n):
    N = n - 1
    return [(d, N - 2 * d) for d in range(0, N // 2)]


def stage_small():
    """Random bordered matrices, n = 9..19, every shape (d, s), opposite and equal pairs, shuffled rows."""
    mods = moduli()
    rng = random.Random(36)
    t0 = time.time()
    for n in (9, 11, 13, 15, 17, 19):
        nm = 0
        for (d, s) in shapes(n):
            eqs = sorted(set([0, d, d // 2, min(d, 1)]))
            for eq in eqs:
                A = gen_bordered(rng, n, d, s, equal_pairs=eq, shuffle=True)
                V = variants_for(n - 1)
                variants = V if (n <= 13 or (d + eq) % 2 == 0) else V[:1] + V[4:7] + V[9:]
                if n == 19 and 3 ** d * 2 ** (s - 1) > 3e6:
                    variants = [v for v in variants if "--slowcheck" not in v]
                verify_and_check(A, "small_n%d_d%d_s%d_eq%d.txt" % (n, d, s, eq), mods, variants)
                nm += 1
        print("small: n = %2d: %d matrices over shapes %s OK  (%.0f s)" % (n, nm, shapes(n), time.time() - t0))
        sys.stdout.flush()


def find_matching(rng, n, d, s, eq, mods, tries=40):
    """Brute force: random M and eta, then choose the border row (eps, x) so that per(A) = +-2^e(n).
    Uses only reference permanents: per(A) = x per(M) + sum_j eps_j per(M with column j replaced by eta)."""
    import numpy as np
    N = n - 1
    target = 2 ** e_of(n)
    for _ in range(tries):
        A = gen_bordered(rng, n, d, s, equal_pairs=eq, shuffle=True)
        vals = ref_perms([[row[:N] for row in A[:N]]] + [replaced_column(A, j) for j in range(N)])
        sums = np.zeros(1, dtype=np.int64)
        for v in vals[1:]:  # each step doubles the table: bit j of the index set  <=>  eps_j = -1
            sums = np.concatenate([sums + v, sums - v])
        hits = []
        for x in (1, -1):
            for sign in (1, -1):
                idx = np.nonzero(sums + x * vals[0] == sign * target)[0]
                hits += [(int(i), x, sign) for i in idx[:50]]
        if not hits:
            continue
        i, x, sign = rng.choice(hits)
        eps = [(-1 if (i >> j) & 1 else 1) for j in range(N)]
        assert x * vals[0] + sum(e * v for e, v in zip(eps, vals[1:])) == sign * target
        A[N] = eps + [x]
        return A, sign * target
    return None, None


def stage_match():
    """Matrices with per(A) = +-2^e(n) exactly (found by brute force), and one-entry flips of them."""
    mods = moduli()
    rng = random.Random(49)
    t0 = time.time()
    signs = {1: 0, -1: 0}
    nflip = nflip_struct = nflip_still = 0
    for n in (9, 11, 13, 15, 17, 19):
        N = n - 1
        todo = [(d, N - 2 * d, eq) for d in sorted(set([0, 1, N // 4, N // 2 - 1])) for eq in sorted(set([0, min(d, 1), d]))]
        found = 0
        for (d, s, eq) in todo:
            A, want = find_matching(rng, n, d, s, eq, mods)
            if A is None:  # some shapes seem to admit no +-2^e(n) border at all (e.g. s = 2 with opposite pairs)
                print("match: n = %d d = %d s = %d eq = %d: no matching border found in 40 random tries (skipped)" % (n, d, s, eq))
                continue
            found += 1
            ref_full = ref_perms([A])[0]  # definition-level value of the complete matrix
            assert ref_full == want and abs(ref_full) == 2 ** e_of(n)
            name = "match_n%d_d%d_s%d_eq%d.txt" % (n, d, s, eq)
            variants = [[], ["--chunk-cols", "3", "--inner", "2", "--threads", "2"], ["--slowcheck"]]
            _, r = verify_and_check(A, name, mods, variants, ref_full=ref_full)
            assert r.rc == 0 and "PASS" in r.result
            signs[1 if ref_full > 0 else -1] += 1
            # negative tests: flip one entry
            pos = [(N, N), (N, rng.randrange(N)), (rng.randrange(N), N), (rng.randrange(N), rng.randrange(N)),
                   (rng.randrange(N), rng.randrange(N)), (rng.randrange(n), rng.randrange(n))]
            for (i, j) in pos:
                B = [row[:] for row in A]
                B[i][j] = -B[i][j]
                refB, rB = verify_and_check(B, "flip_n%d_d%d_s%d_eq%d_%d_%d.txt" % (n, d, s, eq, i, j), mods,
                                            [[], ["--chunk-cols", "4", "--inner", "1"]], check_parts=False)
                nflip += 1
                if rB is None:
                    nflip_struct += 1  # the flip destroyed the pair structure: verifier refused (exit 2)
                elif abs(refB) == 2 ** e_of(n):
                    nflip_still += 1
                    assert rB.rc == 0
                else:
                    assert rB.rc == 1 and "NOT" in rB.result
        assert found >= 5, (n, found)
        print("match: n = %2d (e = %d): %d matching matrices verified, flips so far %d  (%.0f s)"
              % (n, e_of(n), found, nflip, time.time() - t0))
        sys.stdout.flush()
    print("match: signs of the matching permanents: +%d / -%d; %d one-entry flips: %d rejected as NOT +-2^e, "
          "%d still +-2^e (confirmed by the reference), %d refused for broken structure"
          % (signs[1], signs[-1], nflip, nflip - nflip_struct - nflip_still, nflip_still, nflip_struct))
    assert signs[1] > 0 and signs[-1] > 0
    assert nflip - nflip_struct - nflip_still > 0


def stage_format():
    """Input handling and structure failures."""
    mods = moduli()
    rng = random.Random(5)
    A = gen_bordered(rng, 11, 3, 4, equal_pairs=1)
    ref = ref_perms([A])[0]
    base = to_text(A)
    # header, blank lines, CRLF, trailing blanks, comment lines
    variants = {
        "fmt_header.txt": "# 11 x 11 test matrix\nn=11 d=3 s=4\n\n" + base + "\nend\n",
        "fmt_crlf.txt": base.replace("\n", "\r\n"),
        "fmt_spaces.txt": "\n".join("  " + l + " \t" for l in base.splitlines()) + "\n",
        "fmt_sep.txt": "-----\n" + base + "---\n",  # '+/-' lines of another length are ignored (with a warning)
    }
    for name, text in variants.items():
        path = os.path.join(TMP, name)
        with open(path, "w", newline="") as f:
            f.write(text)
        r = run_verify(path)
        COUNT["runs"] += 1
        check_against_reference(A, r, mods, ref_full=ref, check_parts=False)
        if name == "fmt_sep.txt":
            assert "WARNING" in r.err
    bad = {
        "bad_short_row.txt": base[:-3] + "\n",
        "bad_missing_row.txt": "\n".join(base.splitlines()[:-1]) + "\n",
        "bad_char.txt": base.replace("+", "1", 1),
        "bad_empty.txt": "hello\n",
    }
    for name, text in bad.items():
        path = os.path.join(TMP, name)
        with open(path, "w") as f:
            f.write(text)
        r = run_verify(path)
        COUNT["runs"] += 1
        assert r.rc == 2 and "ERROR" in r.err, (name, r.rc, r.err, r.out)
    r = run_verify(os.path.join(TMP, "does_not_exist.txt"))
    assert r.rc == 2
    # structure failures
    N = 10
    T = [row[:] for row in A]
    pair_rows = [i for i in range(N) if sum(1 for k in range(N) if A[k][:N] == A[i][:N]) == 2]
    single_rows = [i for i in range(N) if i not in pair_rows]
    T[single_rows[0]] = A[pair_rows[0]][:]  # three identical rows
    assert classify(T) is None
    cases = {"struct_triple.txt": (T, "group of 3")}
    E = gen_bordered(rng, 11, 3, 4)[:10]  # n = 10: n-1 odd
    E = [row[:10] for row in E]
    cases["struct_odd.txt"] = (E, "odd")
    Z = [row[:] for row in A]  # no single rows: make the four singles two pairs
    Z[single_rows[1]] = Z[single_rows[0]][:]
    Z[single_rows[3]] = Z[single_rows[2]][:]
    assert classify(Z) is None
    cases["struct_nosingle.txt"] = (Z, "no single")
    for name, (B, word) in cases.items():
        r = run_verify(write_matrix(B, name))
        COUNT["runs"] += 1
        assert r.rc == 2 and "structure" in r.err and word in r.err, (name, r.rc, r.err)
    # a sample run never gives a verdict
    r = run_verify(write_matrix(A, "fmt_plain.txt"), extra=["--sample", "5", "--inner", "1", "--elo-bits", "0"])
    assert r.rc == 3 and "sample run" in r.result
    # rows of a pair far apart, border row is taken from the last line only
    print("format: header/CRLF/blank handling, 4 malformed inputs, 3 structure failures, sample exit code: OK")


MID_PLAN = [(21, 4, 12, 1, True), (21, 7, 6, 0, True), (21, 9, 2, 9, False), (23, 6, 10, 2, False), (23, 10, 2, 0, False),
            (25, 5, 14, 0, False), (25, 8, 8, 3, False), (25, 11, 2, 1, False), (27, 9, 8, 2, False)]


def stage_mid29():
    """One n = 29 matrix against Ryser (2^29 subsets: about half a minute of reference time on 2 idle cores)."""
    stage_mid(plan=[(29, 12, 4, 0, False)], seed=29)


def stage_mid(plan=MID_PLAN, seed=77):
    """n = 21..27 against Ryser on the full matrix, default layout and production-like layouts."""
    mods = moduli()
    rng = random.Random(seed)
    t0 = time.time()
    for (n, d, s, eq, parts) in plan:
        A = gen_bordered(rng, n, d, s, equal_pairs=eq)
        N = n - 1
        m4 = (N + 3) // 4  # 4 chunks in 2 vectors, as for n = 49
        variants = [[], ["--chunk-cols", str(m4), "--threads", "2"], ["--chunk-cols", str((N + 5) // 6), "--inner", "6"],
                    ["--inner", "7", "--elo-bits", "5", "--chunk-cols", str(m4)], ["--inner", "3", "--elo-bits", "12"]]
        ref_full, r = verify_and_check(A, "mid_n%d_d%d_s%d_eq%d.txt" % (n, d, s, eq), mods, variants, check_parts=parts,
                                       threads=2)
        print("mid: n = %d d = %d s = %d eq = %d: per(A) = %d = 2^%d * %d, %d terms, %d variants OK  (%.0f s)"
              % (n, d, s, eq, ref_full, e_of(n), ref_full // 2 ** e_of(n), r.terms, len(variants), time.time() - t0))
        sys.stdout.flush()


def rect_poly(a, b):
    """Rook polynomial of a full a x b rectangle: r_k = C(a,k) C(b,k) k!"""
    return [math.comb(a, k) * math.comb(b, k) * math.factorial(k) for k in range(min(a, b) + 1)]


def pmul(x, y):
    out = [0] * (len(x) + len(y) - 1)
    for i, u in enumerate(x):
        for j, v in enumerate(y):
            out[i + j] += u * v
    return out


def pdiv(t, p):
    """Exact division of polynomials (p[0] == 1)."""
    q = [0] * (len(t) - len(p) + 1)
    for k in range(len(q)):
        q[k] = t[k] - sum(p[i] * q[k - i] for i in range(1, min(k, len(p) - 1) + 1))
    assert pmul(q, p) == t
    return q


def padd(x, y, shift=0, mult=1):
    out = x + [0] * max(0, len(y) + shift - len(x))
    for i, v in enumerate(y):
        out[i + shift] += mult * v
    return out


def rook_permanent(n, rects, border_col, border_row, corner):
    """per(J - 2B) = sum_k (-2)^k r_k(B) (n-k)!  where the board B consists of
         * rectangles rects = [(rows, cols)] inside the first N = n-1 rows and columns, pairwise disjoint row sets
           and pairwise disjoint column sets,
         * the cells (i, N) for i in border_col, the cells (N, j) for j in border_row, and (N, N) if corner.
    The rook numbers are obtained by conditioning on the rooks standing in the last row and the last column."""
    polys = [rect_poly(len(r), len(c)) for r, c in rects]
    total = [1]
    for q in polys:
        total = pmul(total, q)
    rect_of_row, rect_of_col = {}, {}
    for idx, (r, c) in enumerate(rects):
        for i in r:
            rect_of_row[i] = idx
        for j in c:
            rect_of_col[j] = idx

    def modified(ci, cj):  # one row removed from rectangle ci, one column removed from rectangle cj (None: nothing)
        t = total
        if ci is not None and ci == cj:
            a, b = len(rects[ci][0]), len(rects[ci][1])
            return pmul(pdiv(t, polys[ci]), rect_poly(a - 1, b - 1))
        if ci is not None:
            a, b = len(rects[ci][0]), len(rects[ci][1])
            t = pmul(pdiv(t, polys[ci]), rect_poly(a - 1, b))
        if cj is not None:
            a, b = len(rects[cj][0]), len(rects[cj][1])
            t = pmul(pdiv(t, polys[cj]), rect_poly(a, b - 1))
        return t

    cache = {}

    def mod(ci, cj):
        if (ci, cj) not in cache:
            cache[(ci, cj)] = modified(ci, cj)
        return cache[(ci, cj)]

    poly = list(total)                      # no rook in the last row or column
    if corner:
        poly = padd(poly, total, 1)         # rook on (N, N)
    for i in border_col:                    # rook on (i, N), none in the last row
        poly = padd(poly, mod(rect_of_row.get(i), None), 1)
    for j in border_row:                    # rook on (N, j), none in the last column
        poly = padd(poly, mod(None, rect_of_col.get(j)), 1)
    count = {}
    for i in border_col:                    # rooks on (i, N) and (N, j)
        for j in border_row:
            key = (rect_of_row.get(i), rect_of_col.get(j))
            count[key] = count.get(key, 0) + 1
    for (ci, cj), mult in count.items():
        poly = padd(poly, mod(ci, cj), 2, mult)
    return sum((-2) ** k * r * math.factorial(n - k) for k, r in enumerate(poly) if k <= n)


def rook_matrix(rng, n, d, s, mode, max_width=3):
    """M = J - 2*(disjoint rectangles): d rectangles on two rows (the pairs), s on one row (the singles).
    mode 'rect': the border row/column extend the rectangle structure (so both rows of a pair have EQUAL
                 border entries);
    mode 'free': arbitrary random border row, pairs get OPPOSITE border entries (the production situation);
    mode 'mixed': arbitrary random border row and column.
    Returns (A, exact permanent by the closed form)."""
    N = n - 1
    assert 2 * d + s == N
    widths = [1] * (d + s)
    budget = N - (d + s)
    for _ in range(rng.randint(0, budget)):  # widen some rectangles, leave some columns free
        t = rng.randrange(d + s)
        if widths[t] < max_width:
            widths[t] += 1
    if rng.random() < 0.3:
        widths[rng.randrange(d + s)] = 0     # one type/single is the all-ones row
    cols = list(range(N))
    rng.shuffle(cols)
    rows = list(range(N))
    rng.shuffle(rows)
    rects, pairs = [], []
    c = 0
    for t in range(d + s):
        rr = [rows.pop(), rows.pop()] if t < d else [rows.pop()]
        if t < d:
            pairs.append(rr)
        if widths[t]:
            rects.append((rr, cols[c:c + widths[t]]))
        c += widths[t]
    free_cols = cols[c:]
    if mode == "rect":
        border_col, border_row, corner = [], [], False
        k = rng.randrange(len(rects) + 1)     # the border column continues rectangle k (or none)
        if k < len(rects):
            border_col = list(rects[k][0])
        k2 = rng.randrange(len(rects) + 2)    # the border row continues rectangle k2, or a few free columns, or none
        if k2 < len(rects):
            border_row = list(rects[k2][1])
            corner = (k2 == k)
        elif k2 == len(rects):
            border_row = free_cols[:rng.randint(0, min(2, len(free_cols)))]
    else:
        border_row = [j for j in range(N) if rng.random() < 0.5]
        corner = rng.random() < 0.5
        if mode == "free":
            border_col = [rng.choice(pr) for pr in pairs] + [i for i in rows if rng.random() < 0.5]
            assert all(len(set(pr) & set(border_col)) == 1 for pr in pairs)
        else:
            border_col = [i for i in range(N) if rng.random() < 0.5]
    A = [[1] * n for _ in range(n)]
    for rr, cc in rects:
        for i in rr:
            for j in cc:
                A[i][j] = -1
    for i in border_col:
        A[i][N] = -1
    for j in border_row:
        A[N][j] = -1
    if corner:
        A[N][N] = -1
    per = rook_permanent(n, rects, border_col, border_row, corner)
    if mode == "rect":
        # independent second closed form: here the whole board is a union of disjoint rectangles
        full = [(list(r) + ([N] if border_row and set(border_row) == set(cc) else []),
                 list(cc) + ([N] if border_col and set(border_col) == set(r) else [])) for r, cc in rects]
        if border_row and not any(set(border_row) == set(cc) for _, cc in rects):
            full.append(([N], list(border_row)))
        poly = [1]
        for r, cc in full:
            poly = pmul(poly, rect_poly(len(r), len(cc)))
        assert per == sum((-2) ** k * v * math.factorial(n - k) for k, v in enumerate(poly) if k <= n)
    return A, per


def rook_run(plan, tag):
    mods = moduli()
    t0 = time.time()
    rng = random.Random(1983 + len(tag))
    for (n, d, s, mode) in plan:
        A, per = rook_matrix(rng, n, d, s, mode)
        assert classify(A) == (d, s), (classify(A), d, s)
        path = write_matrix(A, "rook_%s_n%d_d%d_s%d.txt" % (mode, n, d, s))
        r = run_verify(path, threads=2, extra=["--quiet"])
        COUNT["runs"] += 1
        assert r.rc in (0, 1) and r.errors == 0, (r.rc, r.out[-800:], r.err)
        assert r.res["perA"] == [per % m for m in mods], "rook residues n=%d" % n
        assert r.exact["per(A)"] == per and crt(r.res["perA"], mods) == per
        assert (r.rc == 0) == (abs(per) == 2 ** e_of(n))
        print("%s: n = %d d = %d s = %d (%s border): per(A) = %d (%d bits) OK; %d terms, %d zero-free, %d one-zero, "
              "%.1f ns/term  (%.0f s)" % (tag, n, d, s, mode, per, abs(per).bit_length(), r.terms, r.n0, r.n1, r.ns_cpu,
                                          time.time() - t0))
        sys.stdout.flush()


def stage_rook():
    """Structured matrices whose permanent is known in closed form (rook polynomials)."""
    rng = random.Random(1983)
    # 1. the closed form itself against Ryser on the full matrix
    cnt = 0
    for n in (9, 13, 17, 21):
        for mode in ("rect", "free", "mixed"):
            for _ in range(4):
                N = n - 1
                d = rng.randrange(0, N // 2)
                A, per = rook_matrix(rng, n, d, N - 2 * d, mode)
                assert ref_perms([A], threads=2)[0] == per, (n, mode)
                cnt += 1
    print("rook: closed form == Ryser for %d structured matrices (n = 9..21, three border modes)" % cnt)
    # 2. larger sizes: verifier against the closed form (pure rectangles; every pair has equal border entries)
    rook_run([(29, 10, 8, "rect"), (33, 12, 8, "rect"), (33, 14, 4, "rect"), (37, 16, 4, "rect")], "rook")


def stage_rookb():
    """Same closed form, random border, pairs with opposite border entries (as in production), n up to 39."""
    rook_run([(29, 11, 6, "free"), (33, 13, 6, "free"), (35, 15, 4, "mixed"), (37, 16, 4, "free")], "rookb")


def stage_rook39():
    """Optional (not part of 'all'): n = 39, about 25 cpu-seconds, 8e8 terms of which 45% are zero-free."""
    rook_run([(39, 18, 2, "free")], "rook39")


def stage_prod():
    """n = 49: no reference permanent is affordable. Fast kernel against the naive kernel on sampled blocks."""
    rng = random.Random(4949)
    t0 = time.time()
    plan = [(12, 24, 0, 1000003, []), (12, 24, 3, 1500007, []), (10, 28, 0, 2000003, []), (13, 22, 0, 500009, []),
            (11, 26, 11, 1500007, []), (12, 24, 0, 600011, ["--inner", "6"]), (12, 24, 0, 400009, ["--inner", "7"]),
            (14, 20, 5, 500009, ["--elo-bits", "10"])]
    for idx, (d, s, eq, K, extra) in enumerate(plan):
        A = gen_bordered(rng, 49, d, s, equal_pairs=eq)
        path = write_matrix(A, "prod_n49_d%d_s%d_eq%d_%d.txt" % (d, s, eq, idx))
        off = rng.randrange(K)
        r = run_verify(path, threads=2, extra=["--sample", str(K), "--sample-offset", str(off), "--slowcheck"] + extra)
        COUNT["runs"] += 1
        line = [l for l in r.out.splitlines() if l.startswith("slowcheck")]
        assert r.rc == 3 and line and ": OK" in line[0] and r.errors == 0, (r.rc, r.out[-1500:], r.err)
        assert (r.d, r.s) == (d, s)
        print("prod: n = 49 d = %d s = %d eq = %d %s: %d sampled terms (%d zero-free, %d one-zero): fast == naive  (%.0f s)"
              % (d, s, eq, " ".join(extra), r.terms, r.n0, r.n1, time.time() - t0))
        sys.stdout.flush()


def stage_extreme():
    """n = 49, largest possible column sums: mostly-ones matrices (rook family), and only the outer block that
    contains the term with all z = +1 and all e = +1, where every |c_l| is 22..24 and the product is about 24^48.
    Fast kernel against the naive kernel (checks the int8 / chunk / fold bounds at their extreme)."""
    rng = random.Random(2449)
    for (d, s, mode, extra) in [(12, 24, "free", []), (12, 24, "rect", []), (10, 28, "mixed", []), (13, 22, "free", []),
                                (12, 24, "free", ["--inner", "6"]), (16, 16, "rect", ["--inner", "7", "--elo-bits", "6"])]:
        A, per = rook_matrix(rng, 49, d, s, mode)
        assert classify(A) == (d, s)
        path = write_matrix(A, "extreme_n49_d%d_s%d_%s.txt" % (d, s, mode))
        k = 5
        elo = 8
        if "--inner" in extra:
            k = int(extra[extra.index("--inner") + 1])
        if "--elo-bits" in extra:
            elo = int(extra[extra.index("--elo-bits") + 1])
        p3o = 3 ** (d - k)
        nmajor = p3o * 2 ** (s - 1 - elo)
        r = run_verify(path, threads=2, extra=["--sample", str(nmajor), "--sample-offset", str(p3o - 1), "--slowcheck"] + extra)
        COUNT["runs"] += 1
        line = [l for l in r.out.splitlines() if l.startswith("slowcheck")]
        assert r.rc == 3 and line and ": OK" in line[0] and r.errors == 0, (r.rc, r.out[-1500:], r.err)
        assert r.n0 > 0.9 * r.terms  # (almost) every term of this block is zero-free
        print("extreme: n = 49 d = %d s = %d (%s) %s: block with all signs +: %d terms, %d zero-free: fast == naive"
              % (d, s, mode, " ".join(extra), r.terms, r.n0))
        sys.stdout.flush()


STAGES = {"build": stage_build, "moduli": stage_moduli, "ref": stage_ref, "small": stage_small, "match": stage_match,
          "format": stage_format, "mid": stage_mid, "mid29": stage_mid29, "rook": stage_rook, "rookb": stage_rookb, "prod": stage_prod, "extreme": stage_extreme, "rook39": stage_rook39}

if __name__ == "__main__":
    names = sys.argv[1:] or ["help"]
    if names == ["all"]:
        names = [nm for nm in STAGES if nm not in ("rook39", "mid29")]
    if names == ["help"] or any(nm not in STAGES for nm in names):
        print(__doc__)
        sys.exit(2)
    for nm in names:
        t = time.time()
        STAGES[nm]()
        print("== stage %s passed in %.1f s (so far: %d verifier runs, %d matrices; in reference-checked runs %d zero-free "
              "terms, %d of them on the slow mod-2^64 path, %d one-zero terms)"
              % (nm, time.time() - t, COUNT["runs"], COUNT["matrices"], COUNT["zero_free"], COUNT["slow64"], COUNT["one_zero"]))
        sys.stdout.flush()
