# Generate a near-Hadamard core for the bordered method: d type rows (each to be used twice) + s single rows,
# all distinct rows of the Paley Hadamard matrix of order N (N-1 prime = 3 mod 4), nflip entries flipped in
# distinct single rows and distinct columns, column classes balanced N/2 : N/2. Then parity pre-checks (GF(2) tool).
import numpy as np, sys
import par2
def paley(N):
    """Paley type I Hadamard matrix of order N (N-1 a prime congruent to 3 mod 4)."""
    q=N-1; chi=[-1]*q; chi[0]=0
    for x in range(1,q): chi[x*x%q]=1
    H=np.ones((N,N),dtype=np.int64)
    for i in range(1,N):
        H[i,0]=-1
        for j in range(1,N): H[i,j]=1 if i==j else chi[(i-j)%q]
    assert (H@H.T==N*np.eye(N,dtype=np.int64)).all()
    return H
def charpoly_fast(G):
    G=(np.array(G)%2).astype(np.int64); n=G.shape[0]
    poly=np.array([1],dtype=np.int64)
    for r in range(1,n+1):
        Rw=G[r-1,:r-1]; Cc=G[:r-1,r-1]; As=G[:r-1,:r-1]
        t=np.zeros(r+1,dtype=np.int64); t[0]=1; t[1]=G[r-1,r-1]
        v=Cc.copy()
        for k in range(2,r+1):
            t[k]=(Rw@v)%2; v=(As@v)%2
        poly=np.convolve(t,poly)[:r+1]%2
    return poly
par2.charpoly_mod2=charpoly_fast
def gen(N,d,nflip,seed):
    s=N-2*d; rng=np.random.default_rng(seed); H=paley(N)
    for attempt in range(100000):
        rows=rng.permutation(N)[:d+s]; cols=rng.permutation(N)
        Mx=H[rows][:,cols]*rng.choice([-1,1],size=N)[None,:]*rng.choice([-1,1],size=d+s)[:,None]
        fr=rng.permutation(s)[:nflip]; fc=rng.permutation(N)[:nflip]; flips=[]
        for i,j in zip(fr,fc): Mx[d+i,j]*=-1; flips.append((int(i),int(j)))
        if int(((Mx[d:]<0).sum(0)%2).sum())==N//2: return Mx,flips,attempt
if __name__=="__main__":
    N=int(sys.argv[1]); d=int(sys.argv[2]); nflip=int(sys.argv[3]); seed=int(sys.argv[4]); s=N-2*d
    Mx,flips,att=gen(N,d,nflip,seed)
    G=Mx@Mx.T; off=G-np.diag(np.diag(G))
    M=np.vstack([np.repeat(Mx[:d],2,axis=0),Mx[d:]])
    rng=np.random.default_rng(seed+1)
    y0=par2.per_parity(M); res=[]
    for it in range(2):
        eta=np.concatenate([np.tile([1,-1],d),[1],rng.choice([-1,1],size=s-1)])
        yp=[y0]
        for j in range(N):
            Mj=M.copy(); Mj[:,j]=eta; yp.append(par2.per_parity(Mj))
        odd=0
        for _ in range(16):
            eps=rng.choice([-1,1],size=N)
            A=np.block([[M,eta[:,None]],[eps[None,:],np.array([[1]])]])
            pa=par2.per_parity(A)
            # cross-check against the y parities: S/2 mod 2 is only defined via pass; here just count
            odd+=pa
        res.append((sum(yp),odd))
    fn="core%d_d%d_s%d.txt"%(N,d,s)
    with open(fn,"w") as f:
        f.write("# near-Hadamard core: Paley order %d, d=%d type rows (use each twice) then s=%d single rows; flips (single row index, column) = %s; seed=%d\n"%(N,d,s,flips,seed))
        for r in Mx.tolist(): f.write(" ".join("%2d"%x for x in r)+"\n")
    print("%s: balanced classes after %d attempts; flips=%s; max |off-diagonal Gram| = %d (0 except flipped rows: %d nonzero entries)"%(fn,att,flips,abs(off).max(),int((off!=0).sum())))
    print("   parity pre-check (GF(2) char. poly): y0 parity=%d ; per eta (#odd y_j of %d, #random eps of 16 with per(A)/2^e(n) odd) = %s"%(y0,N+1,res))
