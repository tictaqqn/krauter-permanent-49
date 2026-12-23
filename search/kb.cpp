// kb.cpp : bordered search for sign matrices of odd order n with |per| = 2^(n - floor(log2(n+1))).
//   A = [[M, eta],[eps, x]],  M is N x N (N = n-1 even): d row types used twice, then s single rows.
//   per(A) = x*per(M) + sum_j eps_j v_j,  v_j = sum_{single i} eta_i C_ij  (eta = (+1,-1) on every pair).
// Commands:
//   kb gen  DIR n d seed            write DIR/M.txt
//   kb pass DIR [inner] [chunk_lo chunk_hi]   one Glynn pass, in chunks (resumable): DIR/chunk_XXX.txt
//   kb search DIR seconds [K] [start]         meet-in-the-middle over eta candidates; writes DIR/hit.txt
#include <bits/stdc++.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;
typedef __int128 L; typedef unsigned __int128 U; typedef int64_t I; typedef uint64_t u64;

static string hexU(U x){ char b[40]; snprintf(b,40,"%016llx%016llx",(unsigned long long)(u64)(x>>64),(unsigned long long)(u64)x); return b; }
static U parseU(const string&s){ U x=0; for(char ch:s){ x<<=4; x|=(U)(ch<='9'?ch-'0':(ch|32)-'a'+10);} return x; }
static string dec(L x){ bool s=x<0; U u=s?-(U)x:(U)x; string r; do{ r+=char('0'+(int)(u%10)); u/=10; }while(u); if(s) r+='-'; reverse(r.begin(),r.end()); return r; }
static int eexp(int n){ int lg=0; while((1LL<<(lg+1))<=n+1) lg++; return n-lg; }
static double now(){ return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }

struct Prob { int n,N,d,s; u64 seed; vector<array<int8_t,64>> R,S; };
static Prob load(const string&dir){ Prob P; ifstream f(dir+"/M.txt"); string tag; f>>tag>>P.n>>P.d>>P.s>>P.seed; P.N=P.n-1;
  if(tag!="KB"||P.N!=2*P.d+P.s||P.s<2||(P.s&1)||P.N>64){ fprintf(stderr,"bad M.txt\n"); exit(2);} vector<string> rows(P.N); for(auto&r:rows){ f>>r; if((int)r.size()!=P.N){fprintf(stderr,"bad row\n");exit(2);} }
  auto cv=[&](const string&r){ array<int8_t,64> a; a.fill(0); for(int l=0;l<P.N;l++) a[l]=r[l]=='+'?1:-1; return a; };
  for(int t=0;t<P.d;t++){ if(rows[2*t]!=rows[2*t+1]){fprintf(stderr,"pair mismatch\n");exit(2);} P.R.push_back(cv(rows[2*t])); }
  for(int i=0;i<P.s;i++) P.S.push_back(cv(rows[2*P.d+i])); return P; }

static int cmd_gen(const string&dir,int n,int d,u64 seed){ int N=n-1,s=N-2*d; if(n%2==0||s<2||N>64){fprintf(stderr,"need odd n, s>=2\n");return 2;}
  mt19937_64 g(seed); vector<string> R(d,string(N,'+')),S(s,string(N,'+')); for(auto&r:R)for(auto&c:r)c=(g()&1)?'+':'-'; for(auto&r:S)for(auto&c:r)c=(g()&1)?'+':'-';
  // balance the two column parity classes: exactly N/2 columns with an odd number of '-' among the single rows
  vector<int> want(N,0); for(int l=0;l<N/2;l++)want[l]=1; shuffle(want.begin(),want.end(),g);
  for(int l=0;l<N;l++){ int c=0; for(int i=0;i<s;i++)c^=(S[i][l]=='-'); if(c!=want[l]) S[s-1][l]=(S[s-1][l]=='-')?'+':'-'; }
  ofstream f(dir+"/M.txt"); f<<"KB "<<n<<" "<<d<<" "<<s<<" "<<seed<<"\n"; for(auto&r:R)f<<r<<"\n"<<r<<"\n"; for(auto&r:S)f<<r<<"\n"; return 0; }

// ---------------------------------------------------------------- pass
struct Tab { int in; long T; int8_t* tab; vector<int32_t> w; int8_t a2[256]; int8_t odd[256]; U inv[256]; };
static U inv128(L o){ U x=(U)o; U y=x; for(int i=0;i<7;i++) y*= (U)2 - x*y; return y; } // Newton, o odd
static void mktab(const Prob&P,int in,Tab&B){ B.in=in; B.T=1; for(int i=0;i<in;i++)B.T*=3; B.tab=(int8_t*)aligned_alloc(64,64*B.T); B.w.resize(B.T);
  for(long x=0;x<B.T;x++){ int8_t*t=B.tab+64*x; memset(t,0,64); long y=x; int w=1; for(int i=0;i<in;i++){ int z=(int)(y%3)-1; y/=3; if(z==0)w*=-2; else for(int l=0;l<P.N;l++)t[l]+=z*P.R[i][l]; } B.w[x]=w; }
  for(int v=-128;v<128;v++){ int idx=v&255; if(v==0){B.a2[idx]=0;B.odd[idx]=1;B.inv[idx]=0;continue;} int a=0,o=v; while(o%2==0){o/=2;a++;} B.a2[idx]=a; B.odd[idx]=o; B.inv[idx]=inv128(o); } }

struct Acc { vector<U> C,CT; U PM; long nz0=0,nz1=0; };
static void run_chunk(const Prob&P,const Tab&B,int cb,int chunk,Acc&out){ const int N=P.N,s=P.s,d=P.d,in=B.in,dout=d-in; long TO=1; for(int i=0;i<dout;i++)TO*=3;
  const long nE=1L<<(s-1-cb); out.C.assign((size_t)s*N,0); out.CT.assign((size_t)max(dout,1)*N,0); out.PM=0; long z0=0,z1=0;
  #pragma omp parallel reduction(+:z0,z1)
  { vector<U> C((size_t)s*N,0),CT((size_t)max(dout,1)*N,0); U PM=0; alignas(64) int8_t h[64],nh[64],hs[64]; U Gin[64],Ge[64];
    #pragma omp for schedule(dynamic,4)
    for(long el=0;el<nE;el++){ const long E=((long)chunk<<(s-1-cb))|el; int e[64]; e[0]=1; int sg=1; for(int i=1;i<s;i++){ e[i]=(E>>(i-1)&1)?-1:1; sg*=e[i]; }
      { int t[64]={0}; for(int i=0;i<s;i++) for(int l=0;l<N;l++) t[l]+=e[i]*P.S[i][l]; for(int l=0;l<64;l++) hs[l]=l<N?(int8_t)(t[l]/2):0; }
      for(int j=0;j<N;j++)Ge[j]=0; U PMe=0;
      for(long zo=0;zo<TO;zo++){ int zt[32]; long y=zo; int sh=0,sn=1; memcpy(h,hs,64); for(int i=0;i<dout;i++){ int z=(int)(y%3)-1; y/=3; zt[i]=z; if(z==0){sh++;sn=-sn;} else for(int l=0;l<N;l++)h[l]+=z*P.R[in+i][l]; }
        for(int l=0;l<64;l++) nh[l]=l<N?(int8_t)-h[l]:(int8_t)1;
        const __m256i n0=_mm256_load_si256((const __m256i*)nh),n1=_mm256_load_si256((const __m256i*)(nh+32)); bool any=false; U PMin=0;
        for(long x=0;x<B.T;x++){ const int8_t*tb=B.tab+64*x;
          u64 zm=(u64)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i*)tb),n0))|((u64)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i*)(tb+32)),n1))<<32);
          if(zm&(zm-1)) continue;
          if(!any){ any=true; for(int j=0;j<N;j++)Gin[j]=0; }
          if(zm==0){ z0++; int A=0; I ch=B.w[x]; U O=1; uint8_t cc[64]; int k=0;
            for(int l=0;l<N;l++){ uint8_t c=(uint8_t)(h[l]+tb[l]); cc[l]=c; A+=B.a2[c]; ch*=B.odd[c]; if(++k==8){ O*=(U)(L)ch; ch=1; k=0; } }
            O*=(U)(L)ch; if(A<128) PMin+=O<<A;
            for(int j=0;j<N;j++){ int sft=A-B.a2[cc[j]]; if(sft<128) Gin[j]+=(O*B.inv[cc[j]])<<sft; }
          } else { z1++; int j0=__builtin_ctzll(zm); I ch=B.w[x]; U O=1; int k=0; for(int l=0;l<N;l++){ if(l==j0)continue; ch*=(I)(int8_t)(h[l]+tb[l]); if(++k==8){ O*=(U)(L)ch; ch=1; k=0; } } O*=(U)(L)ch; Gin[j0]+=O; }
        }
        if(any){ const bool ng=sn<0, ngs=(sn*sg)<0;
          for(int j=0;j<N;j++){ U g=Gin[j]<<sh; Ge[j]+= ng?-g:g; U gs=ngs?-g:g; for(int i=0;i<dout;i++){ if(zt[i]>0)CT[(size_t)i*N+j]+=gs; else if(zt[i]<0)CT[(size_t)i*N+j]-=gs; } }
          U pm=PMin<<sh; PMe+= ng?-pm:pm; }
      }
      for(int i=0;i<s;i++){ bool neg=(e[i]*sg)<0; U*c=&C[(size_t)i*N]; if(neg) for(int j=0;j<N;j++)c[j]-=Ge[j]; else for(int j=0;j<N;j++)c[j]+=Ge[j]; }
      PM+= sg<0?-PMe:PMe;
    }
    #pragma omp critical
    { for(size_t i=0;i<C.size();i++)out.C[i]+=C[i]; for(size_t i=0;i<CT.size();i++)out.CT[i]+=CT[i]; out.PM+=PM; }
  }
  out.nz0=z0; out.nz1=z1; }


// ---- pass, version 2: same sums as run_chunk (no pair cofactors), about 2.5x faster.
struct Tab2 { int VR,W; __m256i* Z; };
static void mktab2(const Prob&P,const Tab&B,Tab2&Q){ Q.VR=2*B.in+1; Q.W=(int)((B.T+255)/256); size_t n=(size_t)P.N*Q.VR*Q.W; Q.Z=(__m256i*)aligned_alloc(64,n*32); memset((void*)Q.Z,0,n*32);
  for(long x=0;x<B.T;x++) for(int l=0;l<P.N;l++){ int v=B.tab[64*x+l]; u64*w=(u64*)(Q.Z+((size_t)l*Q.VR+(v+B.in))*Q.W); w[x>>6]|=1ULL<<(x&63); } }
static bool v2_ok(const Prob&P){ int mc=P.d+P.s/2; if(mc>31||P.N%4) return false; double b=pow((double)mc,P.N/4); return b<9.0e18; }
static void run_chunk2(const Prob&P,const Tab&B,const Tab2&Q,int cb,int chunk,Acc&out){ const int N=P.N,s=P.s,d=P.d,in=B.in,dout=d-in,W=Q.W,VR=Q.VR; long TO=1; for(int i=0;i<dout;i++)TO*=3; const int mc=d+s/2;
  const long nE=1L<<(s-1-cb); out.C.assign((size_t)s*N,0); out.CT.assign((size_t)max(dout,1)*N,0); out.PM=0; long z0=0,z1=0; const int W64=W*4;
  #pragma omp parallel reduction(+:z0,z1)
  { vector<U> C((size_t)s*N,0); U PM=0; alignas(64) int8_t h[64],nh[64],hs[64]; U* Gacc=(U*)aligned_alloc(64,(size_t)N*64*sizeof(U)); memset((void*)Gacc,0,(size_t)N*64*sizeof(U)); U G1[64];
    __m256i* ones=(__m256i*)aligned_alloc(64,(size_t)W*32); __m256i* twos=(__m256i*)aligned_alloc(64,(size_t)W*32);
    #pragma omp for schedule(dynamic,4)
    for(long el=0;el<nE;el++){ const long E=((long)chunk<<(s-1-cb))|el; int e[64]; e[0]=1; int sg=1; for(int i=1;i<s;i++){ e[i]=(E>>(i-1)&1)?-1:1; sg*=e[i]; }
      { int t[64]={0}; for(int i=0;i<s;i++) for(int l=0;l<N;l++) t[l]+=e[i]*P.S[i][l]; for(int l=0;l<64;l++) hs[l]=l<N?(int8_t)(t[l]/2):0; }
      for(int j=0;j<N;j++)G1[j]=0; U PMe=0;
      for(long zo=0;zo<TO;zo++){ long y=zo; int sh=0,sn=1; memcpy(h,hs,64); for(int i=0;i<dout;i++){ int z=(int)(y%3)-1; y/=3; if(z==0){sh++;sn=-sn;} else for(int l=0;l<N;l++)h[l]+=z*P.R[in+i][l]; }
        for(int l=0;l<64;l++) nh[l]=l<N?(int8_t)-h[l]:(int8_t)1;
        for(int k=0;k<W;k++){ ones[k]=_mm256_setzero_si256(); twos[k]=_mm256_setzero_si256(); }
        for(int l=0;l<N;l++){ int v=nh[l]; if(v<-in||v>in)continue; const __m256i*z=Q.Z+((size_t)l*VR+(v+in))*W; for(int k=0;k<W;k++){ __m256i b=_mm256_load_si256(z+k),o=_mm256_load_si256(ones+k); _mm256_store_si256(twos+k,_mm256_or_si256(_mm256_load_si256(twos+k),_mm256_and_si256(o,b))); _mm256_store_si256(ones+k,_mm256_or_si256(o,b)); } }
        const u64*on=(const u64*)ones,*tw=(const u64*)twos; const __m256i n0=_mm256_load_si256((const __m256i*)nh),n1=_mm256_load_si256((const __m256i*)(nh+32)); const I swv=sn;
        for(int wi=0;wi<W64;wi++){ long base=(long)wi*64; if(base>=B.T)break; u64 valid= (B.T-base>=64)?~0ULL:((1ULL<<(B.T-base))-1);
          u64 zf=~on[wi]&valid;
          while(zf){ long x=base+__builtin_ctzll(zf); zf&=zf-1; z0++; const int8_t*tb=B.tab+64*x; int A=sh; I p0=1,p1=1,p2=1,p3=1; uint8_t cc[64];
            for(int l=0;l<N;l+=4){ uint8_t c0=(uint8_t)(h[l]+tb[l]),c1=(uint8_t)(h[l+1]+tb[l+1]),c2=(uint8_t)(h[l+2]+tb[l+2]),c3=(uint8_t)(h[l+3]+tb[l+3]); cc[l]=c0;cc[l+1]=c1;cc[l+2]=c2;cc[l+3]=c3;
              A+=B.a2[c0]+B.a2[c1]+B.a2[c2]+B.a2[c3]; p0*=B.odd[c0]; p1*=B.odd[c1]; p2*=B.odd[c2]; p3*=B.odd[c3]; }
            U O=(U)((L)p0*(L)p1)*(U)((L)p2*(L)p3); O*=(U)(L)(swv*(I)B.w[x]); U Y[8]; for(int a=0;a<8;a++){ int sf=A-a; Y[a]=(sf>=0&&sf<128)?O<<sf:0; }
            if(A<128) PMe+=O<<A;
            for(int l=0;l<N;l++){ uint8_t c=cc[l]; Gacc[(size_t)l*64+(uint8_t)(c+32)]+=Y[B.a2[c]]; } }
          u64 oz=on[wi]&~tw[wi]&valid;
          while(oz){ long x=base+__builtin_ctzll(oz); oz&=oz-1; z1++; const int8_t*tb=B.tab+64*x;
            u64 zm=(u64)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i*)tb),n0))|((u64)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i*)(tb+32)),n1))<<32);
            int j0=__builtin_ctzll(zm); int8_t c[64]; for(int l=0;l<N;l++)c[l]=(int8_t)(h[l]+tb[l]); c[j0]=1; I p0=1,p1=1,p2=1,p3=1; for(int l=0;l<N;l+=4){ p0*=c[l]; p1*=c[l+1]; p2*=c[l+2]; p3*=c[l+3]; }
            U O=(U)((L)p0*(L)p1)*(U)((L)p2*(L)p3); O*=(U)(L)(swv*(I)B.w[x]); G1[j0]+=O<<sh; }
        }
      }
      for(int j=0;j<N;j++){ U g=G1[j]; U*ga=Gacc+(size_t)j*64; for(int v=-mc;v<=mc;v++){ U q=ga[v+32]; if(q){ g+=q*B.inv[v&255]; ga[v+32]=0; } } G1[j]=g; }
      for(int i=0;i<s;i++){ bool neg=(e[i]*sg)<0; U*c=&C[(size_t)i*N]; if(neg) for(int j=0;j<N;j++)c[j]-=G1[j]; else for(int j=0;j<N;j++)c[j]+=G1[j]; }
      PM+= sg<0?-PMe:PMe;
    }
    #pragma omp critical
    { for(size_t i=0;i<C.size();i++)out.C[i]+=C[i]; out.PM+=PM; }
    free(Gacc); free(ones); free(twos);
  }
  out.nz0=z0; out.nz1=z1; }

// ---- pass, version 3 (AVX-512 VBMI): products from summed prime exponents, lazy-carry accumulation.
struct Tab3 { int W; __m512i* Z; __m512i Tflag,Ta2e3; U pw[8][100]; vector<uint8_t> wsh,wsn; };
static const int PR3[8]={3,5,7,11,13,17,19,23};
static bool v3_ok(const Prob&P){ return P.d+P.s/2<=24 && __builtin_cpu_supports("avx512vbmi"); }
static void mktab3(const Prob&P,const Tab&B,Tab3&Q){ Q.W=(int)((B.T+511)/512); const int VR=2*B.in+1; size_t n=(size_t)P.N*VR*Q.W; Q.Z=(__m512i*)aligned_alloc(64,n*64); memset((void*)Q.Z,0,n*64);
  for(long x=0;x<B.T;x++) for(int l=0;l<P.N;l++){ int v=B.tab[64*x+l]; u64*w=(u64*)(Q.Z+((size_t)l*VR+(v+B.in))*Q.W); w[x>>6]|=1ULL<<(x&63); }
  alignas(64) uint8_t tf[64],ta[64]; memset(tf,0,64); memset(ta,0,64);
  for(int v=-24;v<=24;v++){ if(!v)continue; int a=0,o=v<0?-v:v; while(o%2==0){o/=2;a++;} int e3=0; while(o%3==0){o/=3;e3++;} uint8_t f=v<0?0x80:0; for(int k=1;k<8;k++) if(o%PR3[k]==0){ f|=1<<(k-1); o/=PR3[k]; } if(o!=1){ fprintf(stderr,"table bug %d\n",v); exit(9);} tf[v+32]=f; ta[v+32]=(uint8_t)(a|(e3<<4)); }
  Q.Tflag=_mm512_load_si512((const void*)tf); Q.Ta2e3=_mm512_load_si512((const void*)ta);
  for(int k=0;k<8;k++){ Q.pw[k][0]=1; for(int i=1;i<100;i++)Q.pw[k][i]=Q.pw[k][i-1]*(U)PR3[k]; }
  Q.wsh.resize(B.T); Q.wsn.resize(B.T); for(long x=0;x<B.T;x++){ int w=B.w[x],k=0; int a=w<0?-w:w; while(a>1){a>>=1;k++;} Q.wsh[x]=(uint8_t)k; Q.wsn[x]=(uint8_t)(w<0); } }
static inline void expo3(const Tab3&Q,__m512i cv,U&O,int&A,int&neg,__m512i&iv,__m512i&a2v){ const __m512i m0f=_mm512_set1_epi8(0x0f); iv=_mm512_add_epi8(cv,_mm512_set1_epi8(32));
  __m512i fl=_mm512_permutexvar_epi8(iv,Q.Tflag),r2=_mm512_permutexvar_epi8(iv,Q.Ta2e3); a2v=_mm512_and_si512(r2,m0f); __m512i e3v=_mm512_and_si512(_mm512_srli_epi16(r2,4),m0f); const __m512i z=_mm512_setzero_si512();
  A=(int)_mm512_reduce_add_epi64(_mm512_sad_epu8(a2v,z)); int e3=(int)_mm512_reduce_add_epi64(_mm512_sad_epu8(e3v,z)); neg=__builtin_popcountll(_mm512_movepi8_mask(fl))&1;
  int e[7]; for(int k=0;k<7;k++) e[k]=__builtin_popcountll(_mm512_test_epi8_mask(fl,_mm512_set1_epi8((char)(1<<k))));
  U a=Q.pw[0][e3]*Q.pw[1][e[0]], b=Q.pw[2][e[1]]*Q.pw[3][e[2]], c=Q.pw[4][e[3]]*Q.pw[5][e[4]], d=Q.pw[6][e[5]]*Q.pw[7][e[6]]; O=(a*b)*(c*d); }
static void run_chunk3(const Prob&P,const Tab&B,const Tab3&Q,int cb,int chunk,Acc&out){ const int N=P.N,s=P.s,d=P.d,in=B.in,dout=d-in,W=Q.W,VR=2*in+1; long TO=1; for(int i=0;i<dout;i++)TO*=3; const int mc=d+s/2;
  const long nE=1L<<(s-1-cb); out.C.assign((size_t)s*N,0); out.CT.assign((size_t)max(dout,1)*N,0); out.PM=0; long z0=0,z1=0; const int W64=W*8; const __mmask64 colmask=(N==64)?~0ULL:((1ULL<<N)-1); const u64 M32=0xffffffffULL;
  #pragma omp parallel reduction(+:z0,z1)
  { vector<U> C((size_t)s*N,0); U PM=0; alignas(64) int8_t h[64],nh[64],hs[64]; alignas(64) uint8_t ib[64],ab[64]; u64* Gacc=(u64*)aligned_alloc(64,(size_t)N*64*32); memset((void*)Gacc,0,(size_t)N*64*32); U G1[64];
    __m512i* ones=(__m512i*)aligned_alloc(64,(size_t)W*64); __m512i* twos=(__m512i*)aligned_alloc(64,(size_t)W*64); const __m512i one8=_mm512_set1_epi8(1);
    #pragma omp for schedule(dynamic,4)
    for(long el=0;el<nE;el++){ const long E=((long)chunk<<(s-1-cb))|el; int e[64]; e[0]=1; int sg=1; for(int i=1;i<s;i++){ e[i]=(E>>(i-1)&1)?-1:1; sg*=e[i]; }
      { int t[64]={0}; for(int i=0;i<s;i++) for(int l=0;l<N;l++) t[l]+=e[i]*P.S[i][l]; for(int l=0;l<64;l++) hs[l]=l<N?(int8_t)(t[l]/2):0; }
      for(int j=0;j<N;j++)G1[j]=0; U PMe=0;
      for(long zo=0;zo<TO;zo++){ long y=zo; int sh=0,sn=0; memcpy(h,hs,64); for(int i=0;i<dout;i++){ int z=(int)(y%3)-1; y/=3; if(z==0){sh++;sn^=1;} else for(int l=0;l<N;l++)h[l]+=z*P.R[in+i][l]; }
        for(int l=0;l<64;l++) nh[l]=l<N?(int8_t)-h[l]:(int8_t)1;
        for(int k=0;k<W;k++){ ones[k]=_mm512_setzero_si512(); twos[k]=_mm512_setzero_si512(); }
        for(int l=0;l<N;l++){ int v=nh[l]; if(v<-in||v>in)continue; const __m512i*z=Q.Z+((size_t)l*VR+(v+in))*W; for(int k=0;k<W;k++){ __m512i b=_mm512_load_si512(z+k),o=_mm512_load_si512(ones+k); _mm512_store_si512(twos+k,_mm512_or_si512(_mm512_load_si512(twos+k),_mm512_and_si512(o,b))); _mm512_store_si512(ones+k,_mm512_or_si512(o,b)); } }
        const u64*on=(const u64*)ones,*tw=(const u64*)twos; const __m512i hv=_mm512_load_si512((const void*)h),nhv=_mm512_load_si512((const void*)nh);
        for(int wi=0;wi<W64;wi++){ long base=(long)wi*64; if(base>=B.T)break; u64 valid=(B.T-base>=64)?~0ULL:((1ULL<<(B.T-base))-1);
          u64 zf=~on[wi]&valid;
          while(zf){ long x=base+__builtin_ctzll(zf); zf&=zf-1; z0++; const __m512i tv=_mm512_load_si512((const void*)(B.tab+64*x)); __m512i cv=_mm512_mask_blend_epi8(colmask,one8,_mm512_add_epi8(hv,tv)); U O; int A,neg; __m512i iv,a2v; expo3(Q,cv,O,A,neg,iv,a2v);
            A+=sh+Q.wsh[x]; if(neg^sn^Q.wsn[x]) O=-O; __m256i Yv[8]; for(int a=0;a<5;a++){ int sf=A-a; U yy=(sf>=0&&sf<128)?O<<sf:0; u64 lo=(u64)yy,hi=(u64)(yy>>64); Yv[a]=_mm256_set_epi64x((long long)(hi>>32),(long long)(hi&M32),(long long)(lo>>32),(long long)(lo&M32)); }
            if(A<128) PMe+=O<<A; _mm512_store_si512((void*)ib,iv); _mm512_store_si512((void*)ab,a2v);
            for(int l=0;l<N;l++){ __m256i*pp=(__m256i*)(Gacc+((size_t)l*64+ib[l])*4); _mm256_store_si256(pp,_mm256_add_epi64(_mm256_load_si256(pp),Yv[ab[l]])); } }
          u64 oz=on[wi]&~tw[wi]&valid;
          while(oz){ long x=base+__builtin_ctzll(oz); oz&=oz-1; z1++; const __m512i tv=_mm512_load_si512((const void*)(B.tab+64*x)); __mmask64 zm=_mm512_cmpeq_epi8_mask(tv,nhv)&colmask; int j0=__builtin_ctzll(zm);
            __m512i cv=_mm512_mask_blend_epi8(colmask&~(1ULL<<j0),one8,_mm512_add_epi8(hv,tv)); U O; int A,neg; __m512i iv,a2v; expo3(Q,cv,O,A,neg,iv,a2v); A+=sh+Q.wsh[x]; if(neg^sn^Q.wsn[x]) O=-O; if(A<128) G1[j0]+=O<<A; }
        }
      }
      for(int j=0;j<N;j++){ U g=G1[j]; u64*ga=Gacc+(size_t)j*64*4; for(int v=-mc;v<=mc;v++){ u64*q=ga+(size_t)(v+32)*4; if(q[0]|q[1]|q[2]|q[3]){ U val=(U)q[0]+((U)q[1]<<32)+((U)q[2]<<64)+((U)q[3]<<96); g+=val*B.inv[v&255]; q[0]=q[1]=q[2]=q[3]=0; } } G1[j]=g; }
      for(int i=0;i<s;i++){ bool neg=(e[i]*sg)<0; U*c=&C[(size_t)i*N]; if(neg) for(int j=0;j<N;j++)c[j]-=G1[j]; else for(int j=0;j<N;j++)c[j]+=G1[j]; }
      PM+= sg<0?-PMe:PMe;
    }
    #pragma omp critical
    { for(size_t i=0;i<C.size();i++)out.C[i]+=C[i]; out.PM+=PM; }
    free(Gacc); free(ones); free(twos);
  }
  out.nz0=z0; out.nz1=z1; }
static string chunkname(const string&dir,int c){ char b[64]; snprintf(b,64,"/chunk_%04d.txt",c); return dir+b; }
static int cmd_pass(const string&dir,int in,int lo,int hi){ Prob P=load(dir); if(in<0)in=min(P.d,8); in=min(in,P.d); Tab B; mktab(P,in,B); int cb=min(8,P.s-1); Tab2 Q2; Tab3 Q3; bool use3=v3_ok(P)&&!getenv("KB_V1")&&!getenv("KB_V2"); bool use2=!use3&&v2_ok(P)&&!getenv("KB_V1"); if(use2)mktab2(P,B,Q2); if(use3)mktab3(P,B,Q3); fprintf(stderr,"kernel v%d\n",use3?3:use2?2:1); int NC=1<<cb; if(hi<0||hi>NC)hi=NC; if(lo<0)lo=0;
  long TO=1; for(int i=0;i<P.d-in;i++)TO*=3; double terms=(double)(1L<<(P.s-1-cb))*TO*B.T; fprintf(stderr,"n=%d N=%d d=%d s=%d inner=%d chunks=%d terms/chunk=%.3g threads=%d\n",P.n,P.N,P.d,P.s,in,NC,terms,omp_get_max_threads());
  for(int c=lo;c<hi;c++){ string fn=chunkname(dir,c); { ifstream t(fn); string w; if(t>>w&&w=="CHUNK"){ string last,x; while(t>>x)last=x; if(last=="END")continue; } }
    double t0=now(); Acc A; if(use3)run_chunk3(P,B,Q3,cb,c,A); else if(use2)run_chunk2(P,B,Q2,cb,c,A); else run_chunk(P,B,cb,c,A); double dt=now()-t0; string tmp=fn+".tmp"; { ofstream f(tmp); f<<"CHUNK "<<P.n<<" "<<P.d<<" "<<P.s<<" "<<P.seed<<" "<<in<<" "<<cb<<" "<<c<<" "<<A.nz0<<" "<<A.nz1<<"\n"<<hexU(A.PM)<<"\n"; for(U v:A.C)f<<hexU(v)<<"\n"; for(int i=0;i<(P.d-in)*P.N;i++)f<<hexU(A.CT[i])<<"\n"; f<<"END\n"; }
    rename(tmp.c_str(),fn.c_str()); fprintf(stderr,"chunk %d/%d  %.1fs  %.2f ns/term(wall)  zero-free %.3f%%  one-zero %.3f%%\n",c,NC,dt,dt*1e9/terms,100.0*A.nz0/terms,100.0*A.nz1/terms); }
  return 0; }

// ---------------------------------------------------------------- search
struct Tot { vector<L> C,CT; L perM; int in,cb; };
static bool load_tot(const string&dir,const Prob&P,Tot&T){ int NC=-1; vector<U> C,CT; U PM=0; size_t nC=(size_t)P.s*P.N,nT=0;
  for(int c=0;NC<0||c<NC;c++){ ifstream f(chunkname(dir,c)); string w; int n,d,s,in,cb,cc; u64 seed; long a,b; if(!(f>>w>>n>>d>>s>>seed>>in>>cb>>cc>>a>>b)||w!="CHUNK"||n!=P.n||d!=P.d||s!=P.s||seed!=P.seed||cc!=c){ fprintf(stderr,"missing or bad chunk %d\n",c); return false; }
    if(NC<0){ NC=1<<cb; T.in=in; T.cb=cb; nT=(size_t)(P.d-in)*P.N; C.assign(nC,0); CT.assign(nT,0); } string h; f>>h; PM+=parseU(h); for(size_t i=0;i<nC;i++){ f>>h; C[i]+=parseU(h); } for(size_t i=0;i<nT;i++){ f>>h; CT[i]+=parseU(h); } f>>h; if(h!="END"){ fprintf(stderr,"truncated chunk %d\n",c); return false; } }
  T.C.resize(nC); T.CT.resize(nT); for(size_t i=0;i<nC;i++)T.C[i]=(L)C[i]; for(size_t i=0;i<nT;i++)T.CT[i]=(L)CT[i]; T.perM=(L)(PM*2); return true; }

struct Buf { I*A,*B,*T; };
static const I BIG=(I)1<<62;
static int g_chains=getenv("KB_CHAINS")?atoi(getenv("KB_CHAINS")):8;
// merge of (a - x) and (a + x) into t (2*sz outputs); a[sz] must be writable (sentinel)
static void merge_pm(I*a,size_t sz,I x,I*t){ a[sz]=BIG;
  if(sz<4096){ size_t p=0,q=0,k=0; while(p<sz){ I u=a[p]-x,v=a[q]+x; I m=-(I)(u<=v); t[k++]=v^((u^v)&m); p-=m; q+=1+m; } while(q<sz)t[k++]=a[q++]+x; return; }
  const int NCH=g_chains; size_t ps[9]; const size_t len=(2*sz)/NCH; for(int c=0;c<=NCH;c++){ size_t k=c*len,lo=k>sz?k-sz:0,hi=min(k,sz); while(lo<hi){ size_t mid=(lo+hi)/2,q=k-mid; if(q>0&&mid<sz&&a[q-1]+x>=a[mid]-x)lo=mid+1; else hi=mid; } ps[c]=lo; }
#define MSTEP(P,Q) { I u=a[P]-x,v=a[Q]+x; I m=-(I)(u<=v); t[P+Q]=v^((u^v)&m); P-=m; Q+=1+m; }
  if(NCH==8){ size_t p0=ps[0],q0=0*len-ps[0],p1=ps[1],q1=1*len-ps[1],p2=ps[2],q2=2*len-ps[2],p3=ps[3],q3=3*len-ps[3],p4=ps[4],q4=4*len-ps[4],p5=ps[5],q5=5*len-ps[5],p6=ps[6],q6=6*len-ps[6],p7=ps[7],q7=7*len-ps[7];
    for(size_t it=0;it<len;it++){ MSTEP(p0,q0) MSTEP(p1,q1) MSTEP(p2,q2) MSTEP(p3,q3) MSTEP(p4,q4) MSTEP(p5,q5) MSTEP(p6,q6) MSTEP(p7,q7) } }
  else { size_t p0=ps[0],q0=0*len-ps[0],p1=ps[1],q1=1*len-ps[1],p2=ps[2],q2=2*len-ps[2],p3=ps[3],q3=3*len-ps[3];
    for(size_t it=0;it<len;it++){ MSTEP(p0,q0) MSTEP(p1,q1) MSTEP(p2,q2) MSTEP(p3,q3) } } }
static bool g_scalar=getenv("KB_SIMD")==0;
static inline void bitonic16(__m512i&a,__m512i&b){ const __m512i rev=_mm512_set_epi64(0,1,2,3,4,5,6,7); __m512i br=_mm512_permutexvar_epi64(rev,b),L=_mm512_min_epi64(a,br),H=_mm512_max_epi64(a,br),t;
  t=_mm512_shuffle_i64x2(L,L,0x4E); L=_mm512_mask_blend_epi64(0xF0,_mm512_min_epi64(L,t),_mm512_max_epi64(L,t)); t=_mm512_shuffle_i64x2(H,H,0x4E); H=_mm512_mask_blend_epi64(0xF0,_mm512_min_epi64(H,t),_mm512_max_epi64(H,t));
  t=_mm512_permutex_epi64(L,0x4E); L=_mm512_mask_blend_epi64(0xCC,_mm512_min_epi64(L,t),_mm512_max_epi64(L,t)); t=_mm512_permutex_epi64(H,0x4E); H=_mm512_mask_blend_epi64(0xCC,_mm512_min_epi64(H,t),_mm512_max_epi64(H,t));
  t=_mm512_permutex_epi64(L,0xB1); L=_mm512_mask_blend_epi64(0xAA,_mm512_min_epi64(L,t),_mm512_max_epi64(L,t)); t=_mm512_permutex_epi64(H,0xB1); H=_mm512_mask_blend_epi64(0xAA,_mm512_min_epi64(H,t),_mm512_max_epi64(H,t)); a=L; b=H; }
// same result as merge_pm; needs sz >= 16 (a power of two), a[sz..sz+8) writable, t 64-byte aligned
static void merge_pm_simd(I*a,size_t sz,I x,I*t){ for(int k=0;k<8;k++)a[sz+k]=BIG; const bool nt=sz>=((size_t)1<<19); size_t p=8,q=0,k=0; __m512i reg=_mm512_sub_epi64(_mm512_loadu_si512((const void*)a),_mm512_set1_epi64(x)); const size_t iters=2*sz/8-1;
  for(size_t it=0;it<iters;it++){ I hp=a[p]-x,hq=a[q]+x; I m=-(I)(hp<=hq); size_t src=q^((p^q)&(size_t)m); I dl=x^((x^-x)&m); __m512i nx=_mm512_add_epi64(_mm512_loadu_si512((const void*)(a+src)),_mm512_set1_epi64(dl)); p+=(size_t)(8&m); q+=(size_t)(8&~m);
    __m512i lo=reg; bitonic16(lo,nx); if(nt)_mm512_stream_si512((__m512i*)(t+k),lo); else _mm512_store_si512((void*)(t+k),lo); k+=8; reg=nx; }
  if(nt){ _mm512_stream_si512((__m512i*)(t+k),reg); _mm_sfence(); } else _mm512_store_si512((void*)(t+k),reg); }
static size_t build(const I*it,int m,bool fix,I*&a,I*&t){ size_t sz=1; a[0]=fix?it[0]:0;
  for(int i=fix?1:0;i<m;i++){ I x=it[i]<0?-it[i]:it[i]; if(sz>=16&&!g_scalar)merge_pm_simd(a,sz,x,t); else merge_pm(a,sz,x,t); swap(a,t); sz*=2; } return sz; }
static void decode(const I*it,int m,bool fix,I target,vector<u64>&out){ out.clear(); int f0=fix?1:0,cnt=m-f0; I cur=0; for(int i=0;i<m;i++)cur+=it[i]; u64 mask=0; if(cur==target)out.push_back(0);
  for(u64 g=1;g<(1ULL<<cnt);g++){ int b=__builtin_ctzll(g); u64 bit=1ULL<<b; if(mask&bit){ cur+=2*it[f0+b]; } else { cur-=2*it[f0+b]; } mask^=bit; if(cur==target)out.push_back(mask); } }
// find signs sig (sig[0] = +1) with sum sig_j*y_j = +tgt or -tgt.  returns 0 none, +1 or -1 the sign of the sum
static int mitm(const L*y,int m,L tgt,Buf&buf,int*sig,long&ncand){ U S1=0; for(int j=0;j<m;j++)S1+=(U)(y[j]<0?-y[j]:y[j]); int bl=0; while(bl<127&&(S1>>bl))bl++; int SH=max(0,bl-60);
  I k[64]; for(int j=0;j<m;j++)k[j]=(I)(y[j]>>SH); int hl=(m+1)/2,hr=m-hl; I W= SH==0?(I)tgt:(I)(m+2);
  size_t na=build(k,hl,true,buf.A,buf.T), nb=build(k+hl,hr,false,buf.B,buf.T); const I*A=buf.A,*B=buf.B; size_t i=0,j=0; vector<pair<I,I>> seen; vector<u64> pl,pr;
  auto test=[&](I a,I b)->int{ for(auto&q:seen)if(q.first==a&&q.second==b)return 0; seen.push_back({a,b}); ncand++; decode(k,hl,true,a,pl); decode(k+hl,hr,false,-b,pr);
    for(u64 ml:pl){ L sl=y[0]; for(int t=1;t<hl;t++)sl+=(ml>>(t-1)&1)?-y[t]:y[t]; for(u64 mr:pr){ L s=sl; for(int t=0;t<hr;t++)s+=(mr>>t&1)?-y[hl+t]:y[hl+t];
        if(s==tgt||s==-tgt){ sig[0]=1; for(int t=1;t<hl;t++)sig[t]=(ml>>(t-1)&1)?-1:1; for(int t=0;t<hr;t++)sig[hl+t]=(mr>>t&1)?-1:1; return s>0?1:-1; } } } return 0; };
  buf.A[na]=BIG; buf.B[nb]=BIG; (void)i; (void)j;
  auto step=[&](size_t&ii,size_t&jj)->int{ I a=A[ii],b=B[jj]; I d0=b-a; I mm=d0>>63; bool c=!mm; I df=(d0^mm)-mm;
    if(__builtin_expect(df<=W,0)){ if(c){ for(size_t q=jj;q<nb&&B[q]-a<=W;q++){ int r=test(a,B[q]); if(r)return r; } } else { for(size_t q=ii;q<na&&A[q]-b<=W;q++){ int r=test(A[q],b); if(r)return r; } } }
    ii+=1+mm; jj-=mm; return 0; };
  if(!g_scalar&&na>=16&&nb>=16){ const I JB=(I)1<<61; for(int k=0;k<8;k++){ buf.A[na+k]=JB; buf.B[nb+k]=JB; }
    auto around=[&](I c)->int{ const I r=2*W+2; const I*a0=lower_bound(A,A+na,c-r),*a1=upper_bound(A,A+na,c+r),*b0=lower_bound(B,B+nb,c-r),*b1=upper_bound(B,B+nb,c+r);
      for(const I*pa=a0;pa<a1;pa++)for(const I*pb=b0;pb<b1;pb++){ I df=*pa-*pb; if(df<0)df=-df; if(df<=W){ int rr=test(*pa,*pb); if(rr)return rr; } } return 0; };
    const __m512i one=_mm512_set1_epi64(1),thr=_mm512_set1_epi64(2*W+1); size_t pa=0,pb=0; __m512i reg,prev=_mm512_set1_epi64(INT64_MIN/2);
    { bool c=2*A[0]<=2*B[0]+1; if(c){ reg=_mm512_slli_epi64(_mm512_loadu_si512((const void*)A),1); pa=8; } else { reg=_mm512_add_epi64(_mm512_slli_epi64(_mm512_loadu_si512((const void*)B),1),one); pb=8; } }
    const size_t iters=(na+nb)/8-1; alignas(64) I tmp[8];
    for(size_t it=0;it<=iters;it++){ __m512i lo;
      if(it<iters){ I ha=2*A[pa],hb=2*B[pb]+1; I m=-(I)(ha<=hb); const I*src=(m?A+pa:B+pb); __m512i nx=_mm512_slli_epi64(_mm512_loadu_si512((const void*)src),1); nx=_mm512_add_epi64(nx,_mm512_set1_epi64(1+m)); pa+=(size_t)(8&m); pb+=(size_t)(8&~m); lo=reg; bitonic16(lo,nx); reg=nx; }
      else lo=reg;
      __m512i sh=_mm512_alignr_epi64(lo,prev,7); __mmask8 ev=_mm512_cmple_epi64_mask(_mm512_sub_epi64(lo,sh),thr); prev=lo;
      if(__builtin_expect(ev!=0,0)){ _mm512_store_si512((void*)tmp,lo); for(int k=0;k<8;k++) if(ev>>k&1){ int rr=around(tmp[k]>>1); if(rr)return rr; } } }
    return 0; }
  const size_t tot=na+nb;
  if(tot<16384){ size_t ii=0,jj=0; for(size_t k=0;k<tot;k++){ int r=step(ii,jj); if(r)return r; } return 0; }
  size_t ps[5]; const size_t len=tot/4; for(int c=0;c<=4;c++){ size_t k=c*len,lo=k>nb?k-nb:0,hi=min(k,na); while(lo<hi){ size_t mid=(lo+hi)/2,q=k-mid; if(q>0&&mid<na&&B[q-1]>=A[mid])lo=mid+1; else hi=mid; } ps[c]=lo; }
  size_t i0=ps[0],j0=0*len-ps[0],i1=ps[1],j1=len-ps[1],i2=ps[2],j2=2*len-ps[2],i3=ps[3],j3=3*len-ps[3];
  for(size_t k=0;k<len;k++){ int r; if((r=step(i0,j0)))return r; if((r=step(i1,j1)))return r; if((r=step(i2,j2)))return r; if((r=step(i3,j3)))return r; }
  for(size_t k=4*len;k<tot;k++){ int r=step(i3,j3); if(r)return r; }
  return 0; }

static int cmd_search(const string&dir,double seconds,long K,long start){ Prob P=load(dir); Tot T; if(!load_tot(dir,P,T))return 2; const int N=P.N,s=P.s,n=P.n,eN=eexp(N),en=eexp(n); const L tgt=(L)1<<(en-eN); const L msk=((L)1<<eN)-1;
  if(T.perM&msk){ fprintf(stderr,"per(M) not divisible by 2^%d: overflow or bug\n",eN); return 3; } const L y0=T.perM>>eN;
  // rank the 2^(s-1) candidates for eta by the Euclidean norm of y (smallest first)
  const long NCAND=1L<<(s-1); double sc=0; for(L v:T.C){ double x=ldexp((double)v,-eN); sc+=x*x; } sc=1/sqrt(sc); vector<double> Cd((size_t)s*N); for(size_t i=0;i<Cd.size();i++)Cd[i]=ldexp((double)T.C[i],-eN)*sc; double y0d=(double)y0*sc;
  vector<float> nrm(NCAND); { vector<double> v(N,0); for(int i=0;i<s;i++)for(int j=0;j<N;j++)v[j]+=Cd[(size_t)i*N+j]; long pat=0; for(long g=0;;){ double q=y0d*y0d; for(int j=0;j<N;j++)q+=v[j]*v[j]; nrm[pat]=(float)q; if(++g>=NCAND)break; int b=__builtin_ctzl(g); long bit=1L<<b; double f=(pat&bit)?2.0:-2.0; const double*c=&Cd[(size_t)(b+1)*N]; for(int j=0;j<N;j++)v[j]+=f*c[j]; pat^=bit; } }
  if(K<=0||K>NCAND)K=NCAND; vector<uint32_t> order; { vector<float> tmp(nrm); nth_element(tmp.begin(),tmp.begin()+(K-1),tmp.end()); float thr=tmp[K-1]; for(long p=0;p<NCAND;p++)if(nrm[p]<=thr)order.push_back((uint32_t)p); sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){ return nrm[a]<nrm[b]||(nrm[a]==nrm[b]&&a<b); }); }
  double med; { vector<float> tmp(nrm); nth_element(tmp.begin(),tmp.begin()+NCAND/2,tmp.end()); med=sqrt(tmp[NCAND/2]); }
  fprintf(stderr,"n=%d e=%d target sum +-%d  candidates=%ld (of %ld)  |y| best %.3g  K-th %.3g  median %.3g (x %.3g)\n",n,en,(int)tgt,(long)order.size(),NCAND,sqrt(nrm[order[0]])/sc,sqrt(nrm[order.back()])/sc,med/sc,1.0);
  { double cum=0,c0=exp2(n-0.33-(tgt==1?1:0)); long k1=-1,k2=-1,k3=-1; for(size_t k=0;k<order.size();k++){ cum+=c0/(sqrt((double)nrm[order[k]])/sc); if(k1<0&&cum>=1)k1=k+1; if(k2<0&&cum>=2)k2=k+1; if(k3<0&&cum>=3)k3=k+1; }
    fprintf(stderr,"formula: expected hits reach 1 after %ld tries, 2 after %ld, 3 after %ld; over all %ld listed candidates %.3g\n",k1,k2,k3,(long)order.size(),cum); }
  const int m=N+1,hl=(m+1)/2,hr=m-hl; const size_t cap=(size_t)1<<max(hl-1,hr); atomic<long> next(start); atomic<bool> stop(false); long tries=0,dead=0,ncand=0,dead3=0; double pred=0; const double t0=now(); double tlog=t0;
  #pragma omp parallel
  { Buf buf; buf.A=(I*)aligned_alloc(64,(cap+8)*8); buf.B=(I*)aligned_alloc(64,(cap+8)*8); buf.T=(I*)aligned_alloc(64,(cap+8)*8); L y[65]; int sig[65]; long lt=0,ld=0,lc=0,ld3=0; double lp=0;
    while(!stop){ long idx=next++; if(idx>=(long)order.size())break; if(now()-t0>seconds)break; long pat=order[idx]; int eta[64]; eta[0]=1; for(int i=1;i<s;i++)eta[i]=(pat>>(i-1)&1)?-1:1;
      y[0]=y0; bool bad=false,anyodd=(y0&1); L tot=y0; double q=(double)y0*(double)y0; for(int j=0;j<N;j++){ L v=0; for(int i=0;i<s;i++)v+= eta[i]>0?T.C[(size_t)i*N+j]:-T.C[(size_t)i*N+j]; if(v&msk)bad=true; y[j+1]=v>>eN; anyodd|=(bool)(y[j+1]&1); tot+=y[j+1]; double x=(double)y[j+1]; q+=x*x; }
      if(bad){ fprintf(stderr,"v not divisible by 2^%d at candidate %ld: overflow or bug\n",eN,idx); stop=true; break; }
      lt++; lp+=exp2(n-0.33-(tgt==1?1:0))/sqrt(q);
      bool all3=true; for(int j=0;j<m&&all3;j++){ L r3=y[j]%3; if(r3!=0)all3=false; }
      if(all3){ ld3++; } else if(!anyodd&&tgt==2&&(tot&3)!=2){ ld++; }
      else { int r=mitm(y,m,tgt,buf,sig,lc);
        if(r){
          #pragma omp critical
          { if(!stop){ stop=true; int x=sig[0]*r; L S=0; for(int j=0;j<m;j++)S+=sig[j]*y[j]; S*=r; L per=S<<eN;
              string fn=dir+"/hit.txt"; ofstream f(fn); f<<"KBHIT "<<n<<" "<<en<<" "<<dec(per)<<" d="<<P.d<<" s="<<s<<" seed="<<P.seed<<" candidate="<<idx<<" pattern="<<pat<<"\n";
              for(int t=0;t<P.d;t++)for(int c=0;c<2;c++){ for(int l=0;l<N;l++)f<<(P.R[t][l]>0?'+':'-'); f<<(c==0?'+':'-')<<"\n"; }
              for(int i=0;i<s;i++){ for(int l=0;l<N;l++)f<<(P.S[i][l]>0?'+':'-'); f<<(eta[i]>0?'+':'-')<<"\n"; }
              for(int j=1;j<m;j++)f<<(sig[j]*r>0?'+':'-'); f<<(x>0?'+':'-')<<"\n";
              printf("HIT n=%d per=%s (2^%d) candidate=%ld time=%.1f\n",n,dec(per).c_str(),en,idx,now()-t0); fflush(stdout); } } } }
      if(omp_get_thread_num()==0&&now()-tlog>60){ tlog=now(); fprintf(stderr,"[%.0fs] next=%ld\n",tlog-t0,(long)next); }
    }
    #pragma omp critical
    { tries+=lt; dead+=ld; ncand+=lc; pred+=lp; dead3+=ld3; }
    free(buf.A); free(buf.B); free(buf.T);
  }
  double dt=now()-t0; fprintf(stderr,"all-divisible-by-3 candidates=%ld\n",dead3); fprintf(stderr,"tries=%ld (start %ld) parity-dead=%ld near-pairs=%ld expected-hits-by-formula=%.4g time=%.1fs (%.3f s/try/thread) %s\n",tries,start,dead,ncand,pred,dt,dt*omp_get_max_threads()/max(1L,tries),stop?"HIT":"no hit");
  printf("SEARCH n=%d d=%d s=%d tries=%ld predicted=%.4g hit=%d next=%ld\n",n,P.d,s,tries,pred,(int)stop.load(),(long)next); return stop?0:1; }

static int cmd_mbench(int m,int bits,int reps){ long tot=0; double t0=now();
  #pragma omp parallel reduction(+:tot)
  { mt19937_64 g(12345+omp_get_thread_num()); int hl=(m+1)/2,hr=m-hl; size_t cap=(size_t)1<<max(hl-1,hr); Buf buf; buf.A=(I*)aligned_alloc(64,(cap+8)*8); buf.B=(I*)aligned_alloc(64,(cap+8)*8); buf.T=(I*)aligned_alloc(64,(cap+8)*8); L y[65]; int sig[65]; long nc=0;
    for(int r=0;r<reps;r++){ for(int j=0;j<m;j++){ U x=((U)g()<<64)|g(); x>>=(128-bits); x|=1; y[j]=(g()&1)?(L)x:-(L)x; } y[1]&=~(L)1; int rr=mitm(y,m,2,buf,sig,nc); tot+=rr!=0; }
    #pragma omp critical
    fprintf(stderr,"thread %d near-pairs %ld\n",omp_get_thread_num(),nc);
    free(buf.A); free(buf.B); free(buf.T); }
  double dt=now()-t0; printf("mbench m=%d bits=%d reps=%d threads=%d: %.3f s per try per thread, hits %ld\n",m,bits,reps,omp_get_max_threads(),dt/reps,tot); return 0; }
// planted test: random items with a hidden sign choice whose sum is +-tgt; the search must return a valid solution
static int cmd_ptest(int m,int bits,int reps,int tg){ mt19937_64 g(777); int hl=(m+1)/2,hr=m-hl; size_t cap=(size_t)1<<max(hl-1,hr); Buf buf; buf.A=(I*)aligned_alloc(64,(cap+8)*8); buf.B=(I*)aligned_alloc(64,(cap+8)*8); buf.T=(I*)aligned_alloc(64,(cap+8)*8); int ok=0; long nc=0;
  for(int r=0;r<reps;r++){ L y[65]; int sg[65],sig[65]; L S=0; for(int j=0;j<m;j++){ U x=((U)g()<<64)|g(); x>>=(128-bits); y[j]=(g()&1)?(L)x:-(L)x; sg[j]=(g()&1)?1:-1; } int pos=(int)(g()%m); for(int j=0;j<m;j++)if(j!=pos)S+=sg[j]*y[j]; y[pos]=sg[pos]*(((g()&1)?(L)tg:-(L)tg)-S);
    int rr=mitm(y,m,tg,buf,sig,nc); L chk=0; for(int j=0;j<m;j++)chk+=sig[j]*y[j]; bool good=rr!=0&&sig[0]==1&&(chk==(L)tg*rr); ok+=good; printf("planted %d: returned %d, exact sum %s, %s\n",r,rr,dec(chk).c_str(),good?"valid":"INVALID"); }
  printf("ptest m=%d bits=%d target=%d: %d/%d valid, near-pairs %ld\n",m,bits,tg,ok,reps,nc); return ok==reps?0:1; }
int main(int c,char**v){ if(c>1&&string(v[1])=="mbench")return cmd_mbench(atoi(v[2]),atoi(v[3]),atoi(v[4])); if(c>1&&string(v[1])=="ptest")return cmd_ptest(atoi(v[2]),atoi(v[3]),atoi(v[4]),atoi(v[5])); if(c<3){ fprintf(stderr,"usage: kb gen DIR n d seed | kb pass DIR [inner] [lo hi] | kb search DIR seconds [K] [start]\n"); return 2; } string cmd=v[1],dir=v[2];
  if(cmd=="gen")return cmd_gen(dir,atoi(v[3]),atoi(v[4]),strtoull(v[5],0,10));
  if(cmd=="pass")return cmd_pass(dir,c>3?atoi(v[3]):-1,c>4?atoi(v[4]):-1,c>5?atoi(v[5]):-1);
  if(cmd=="search")return cmd_search(dir,atof(v[3]),c>4?atol(v[4]):0,c>5?atol(v[5]):0);
  return 2; }
