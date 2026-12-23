#!/usr/bin/env bash
# Re-verify data/A49.txt with the independent verifier. Exit code 0 means per(A) = +2^44 or -2^44.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
python3 tools/convert.py same data/A49.txt data/min49.txt
g++ -O3 -march=native -fopenmp -std=c++17 -o verify/verify_bordered verify/verify_bordered.cpp
verify/verify_bordered --threads "${THREADS:-4}" --quiet data/A49.txt | tee logs/verify_rerun.log | tail -4
