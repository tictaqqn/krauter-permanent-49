# Parity of per(A)/2^(n-L) for a +-1 matrix A, in polynomial time:
#   per(A)/2^(n-L) = sum_{k: s2(n-k)=L} r_k(B)  (mod 2),  r_k(B) = e_k(B B^T)  (mod 2)
# (e_k = sum of principal k x k minors = coefficient of the characteristic polynomial; Cauchy-Binet + det^2=det mod 2)
import numpy as np
def charpoly_mod2(G):
    """coefficients c[0..n] of det(xI - G) mod 2, c[k] = e_k(G) mod 2 (c[0]=1). Berkowitz, division-free."""
    G=(np.array(G)%2).astype(np.int64); n=G.shape[0]
    poly=np.array([1],dtype=np.int64)
    for r in range(1,n+1):
        a=G[r-1,r-1]; Rw=G[r-1,:r-1]; Cc=G[:r-1,r-1]; As=G[:r-1,:r-1]
        t=np.zeros(r+1,dtype=np.int64); t[0]=1; t[1]=a
        v=Cc.copy()
        for k in range(2,r+1):
            t[k]=(Rw@v)%2
            v=(As@v)%2
        new=np.zeros(r+1,dtype=np.int64)
        for i in range(r+1):
            # new[i] = sum_j t[i-j]*poly[j]
            lo=max(0,i-(len(poly)-1)); 
            s=0
            for j in range(len(poly)):
                if 0<=i-j<=r: s+=t[i-j]*poly[j]
            new[i]=s%2
        poly=new
    return poly
def L_of(n):
    L=0
    while (1<<(L+1))<=n+1: L+=1
    return L
def per_parity(A):
    """(per(A)/2^(n-L)) mod 2 for a square +-1 matrix A"""
    A=np.array(A); n=A.shape[0]; L=L_of(n)
    B=((1-A)//2).astype(np.int64)
    c=charpoly_mod2(B@B.T)
    return sum(int(c[k]) for k in range(n+1) if bin(n-k).count('1')==L)%2
def rook_parity_rect(B,k):
    """r_k(B) mod 2 for a rectangular 0/1 matrix B"""
    B=np.array(B).astype(np.int64)
    if k>B.shape[0] or k>B.shape[1]: return 0
    return int(charpoly_mod2(B@B.T)[k])
if __name__=="__main__":
    rng=np.random.default_rng(3)
    def perm(M):
        n=len(M); dp={0:1}
        for i in range(n):
            nd={}
            for m,v in dp.items():
                for j in range(n):
                    if not m>>j&1: nd[m|1<<j]=nd.get(m|1<<j,0)+v*int(M[i][j])
            dp=nd
        return dp[(1<<n)-1]
    cnt=0
    for n in (3,4,5,6,7,8,9,10,11,12,13):
        for _ in range(12 if n<12 else 4):
            A=rng.choice([-1,1],size=(n,n),p=[0.3,0.7] if _%2 else [0.5,0.5])
            p=perm(A); e=n-L_of(n)
            assert p%(1<<e)==0
            assert (p>>e)%2==per_parity(A),(n,p)
            cnt+=1
    print("per_parity verified on",cnt,"random matrices n=3..13")
