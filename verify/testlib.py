"""Helpers shared by the test scripts of verify_bordered (matrix generation, running, parsing, CRT)."""
import os
import random
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VERIFY = os.path.join(HERE, "verify_bordered")
REF = os.path.join(HERE, "ref_perm")
TMP = os.path.join(HERE, "tmp")
os.makedirs(TMP, exist_ok=True)

MAX_THREADS = 2  # machine rule for the test runs


def e_of(n):
    """e(n) = n - floor(log2(n+1))"""
    return n - ((n + 1).bit_length() - 1)


def to_text(A):
    return "\n".join("".join("+" if v > 0 else "-" for v in row) for row in A) + "\n"


def write_matrix(A, name, header=None):
    path = os.path.join(TMP, name)
    with open(path, "w") as f:
        if header:
            f.write(header + "\n")
        f.write(to_text(A))
    return path


def gen_bordered(rng, n, d, s, equal_pairs=0, shuffle=True):
    """Random bordered matrix: d row types used twice + s distinct single rows, random border.
    equal_pairs = number of pairs whose two last-column entries are EQUAL (the others are opposite)."""
    N = n - 1
    assert 2 * d + s == N and s >= 2 and s % 2 == 0
    rows = set()
    while len(rows) < d + s:
        rows.add(tuple(rng.choice((-1, 1)) for _ in range(N)))
    rows = list(rows)
    rng.shuffle(rows)
    body = []
    for t in range(d):
        e = rng.choice((-1, 1))
        e2 = e if t < equal_pairs else -e
        body.append(list(rows[t]) + [e])
        body.append(list(rows[t]) + [e2])
    for i in range(s):
        body.append(list(rows[d + i]) + [rng.choice((-1, 1))])
    if shuffle:
        rng.shuffle(body)
    last = [rng.choice((-1, 1)) for _ in range(n)]
    return body + [last]


def ref_perms(mats, expand=False, threads=1):
    """Definition-level permanents (Ryser on the full matrix, or permutation expansion) of a list of matrices."""
    fd, path = tempfile.mkstemp(dir=TMP, suffix=".ref.txt")
    with os.fdopen(fd, "w") as f:
        for A in mats:
            f.write(to_text(A))
            f.write("\n")
    cmd = [REF] + (["--expand"] if expand else []) + ["--threads", str(min(threads, MAX_THREADS)), path]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()
    os.unlink(path)
    assert len(out) == len(mats), (len(out), len(mats))
    return [int(v) for v in out]


def moduli():
    out = subprocess.run([VERIFY, "--moduli"], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "moduli:" and out[1] == "2^64"
    return [2 ** 64] + [int(v) for v in out[2:]]


class Run:
    pass


def run_verify(path, threads=1, extra=(), timeout=115):
    cmd = [VERIFY, "--threads", str(min(threads, MAX_THREADS))] + list(extra) + [path]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    r = Run()
    r.rc, r.out, r.err, r.cmd = p.returncode, p.stdout, p.stderr, " ".join(cmd)
    r.res = {}
    r.exact = {}
    for line in p.stdout.splitlines():
        m = re.match(r"residues (\S+) : (\d+) (\d+) (\d+) (\d+)$", line)
        if m:
            r.res[m.group(1)] = [int(m.group(i)) for i in range(2, 6)]
        m = re.match(r"exact (per\(M\)|per\(A\)) = (-?\d+) ", line)
        if m:
            r.exact[m.group(1)] = int(m.group(2))
        m = re.match(r"exact y\[(\d+)\] = .* = (-?\d+) ", line)
        if m:
            r.exact["y%d" % int(m.group(1))] = int(m.group(2))
        if line.startswith("RESULT:"):
            r.result = line
        m = re.match(r"structure: d = (\d+) .* s = (\d+) single", line)
        if m:
            r.d, r.s = int(m.group(1)), int(m.group(2))
        m = re.match(r"stats: terms evaluated = (\d+), zero-free = (\d+) .*one-zero = (\d+) .*internal errors = (\d+)", line)
        if m:
            r.terms, r.n0, r.n1, r.errors = (int(m.group(i)) for i in range(1, 5))
        m = re.match(r"paths: .*: (\d+)$", line)
        if m:
            r.nfb = int(m.group(1))
        m = re.match(r"time: .* ns per term: ([\d.]+) cpu", line)
        if m:
            r.ns_cpu = float(m.group(1))
    return r


def crt(res, mods):
    """Symmetric CRT representative."""
    x, M = 0, 1
    for r, m in zip(res, mods):
        t = ((r - x) * pow(M, -1, m)) % m
        x += M * t
        M *= m
    return x - M if 2 * x > M else x


def replaced_column(A, j):
    """M with column j replaced by the border column eta (N x N)."""
    N = len(A) - 1
    return [[(A[i][N] if l == j else A[i][l]) for l in range(N)] for i in range(N)]


def check_against_reference(A, r, mods, ref_full=None, check_parts=True, threads=1):
    """Compare a verifier run with definition-level permanents. Returns the reference per(A)."""
    n = len(A)
    N = n - 1
    if ref_full is None:
        ref_full = ref_perms([A], threads=threads)[0]
    assert r.rc in (0, 1), (r.rc, r.out, r.err)
    assert r.errors == 0
    assert r.res["perA"] == [ref_full % m for m in mods], ("perA residues", r.res["perA"], ref_full)
    assert crt(r.res["perA"], mods) == ref_full
    assert r.exact["per(A)"] == ref_full
    if check_parts:
        mats = [[row[:N] for row in A[:N]]] + [replaced_column(A, j) for j in range(N)]
        vals = ref_perms(mats, threads=threads)
        assert r.res["perM"] == [vals[0] % m for m in mods], "perM residues"
        assert r.exact["per(M)"] == vals[0]
        for j in range(N):
            assert r.res["v[%d]" % (j + 1)] == [vals[j + 1] % m for m in mods], "v[%d] residues" % (j + 1)
            assert r.exact["y%d" % (j + 1)] * 2 ** e_of(N) == vals[j + 1]
    target = 2 ** e_of(n)
    if abs(ref_full) == target:
        assert r.rc == 0 and ("= %s2^%d " % ("+" if ref_full > 0 else "-", e_of(n))) in r.result, r.result
    else:
        assert r.rc == 1 and "NOT" in r.result, r.result
    return ref_full
