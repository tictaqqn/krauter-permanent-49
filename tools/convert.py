#!/usr/bin/env python3
"""Convert a sign matrix between the two text formats used here, or check that two files hold the same matrix.

  +/- format : n lines of n characters '+' or '-' (other lines ignored)            e.g. data/A49.txt
  min format : first line 'n claimed_permanent', then n lines of n entries 1 / -1  e.g. data/min49.txt

usage: convert.py to-min  A49.txt  PERMANENT > min49.txt
       convert.py to-pm   min49.txt          > A49.txt
       convert.py same    file1 file2
"""
import sys
def read(path):
    L=[l.strip() for l in open(path)]
    pm=[l for l in L if l and set(l)<={'+','-'}]
    if pm and all(len(r)==len(pm) for r in pm): return [[1 if c=='+' else -1 for c in r] for r in pm]
    rows=[l.split() for l in L if l]
    if len(rows[0])==2 and len(rows)-1==int(rows[0][0]): rows=rows[1:]
    M=[[int(x) for x in r] for r in rows]
    assert all(len(r)==len(M) for r in M) and all(x in (1,-1) for r in M for x in r), 'not a square sign matrix'
    return M
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='to-min':
        M=read(sys.argv[2]); print(len(M),int(sys.argv[3])); sys.stdout.write('\n'.join(' '.join(str(x) for x in r) for r in M))
    elif cmd=='to-pm':
        M=read(sys.argv[2]); print('\n'.join(''.join('+' if x>0 else '-' for x in r) for r in M))
    elif cmd=='same':
        a,b=read(sys.argv[2]),read(sys.argv[3]); print('same matrix' if a==b else 'DIFFERENT'); sys.exit(0 if a==b else 1)
    else: sys.exit(__doc__)
