# Compare the per(M) and single-row cofactor sums of two runs (pair-row lines are ignored).
import sys,glob,os
def tot(d):
    PM=0; C=None; n=0
    for f in sorted(glob.glob(d+'/chunk_*.txt')):
        L=open(f).read().split('\n'); h=L[0].split(); N=int(h[1])-1; s=int(h[3]); assert L[-2]=='END' or L[-1]=='END'
        v=[int(x,16) for x in L[1:2+s*N]]; PM=(PM+v[0])%2**128; C=v[1:] if C is None else [(a+b)%2**128 for a,b in zip(C,v[1:])]; n+=1
    return n,PM,C
a=tot(sys.argv[1]); b=tot(sys.argv[2]); print('chunks',a[0],b[0],'per(M) equal',a[1]==b[1],'cofactors equal',a[2]==b[2],'entries',len(a[2]))
