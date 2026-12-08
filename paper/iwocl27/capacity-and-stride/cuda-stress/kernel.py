import triton
import triton.language as tl

@triton.jit
def mm(A,B,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BLOCK_POINTERS:tl.constexpr,
       BM:tl.constexpr=64,BN:tl.constexpr=64,BK:tl.constexpr=32):
 i=tl.program_id(0)*BM+tl.arange(0,BM)
 j=tl.program_id(1)*BN+tl.arange(0,BN)
 k=tl.arange(0,BK)
 if BLOCK_POINTERS:
  ap=tl.make_block_ptr(A,(M,K),(K,1),(tl.program_id(0)*BM,0),(BM,BK),(1,0))
  bp=tl.make_block_ptr(B,(K,N),(N,1),(0,tl.program_id(1)*BN),(BK,BN),(1,0))
 acc=tl.full((BM,BN),0,tl.float32)
 for t in range(tl.cdiv(K,BK)):
  kk=t*BK+k
  if BLOCK_POINTERS:
   x=tl.load(ap,boundary_check=(0,1),padding_option='zero')
   w=tl.load(bp,boundary_check=(0,1),padding_option='zero')
   ap=tl.advance(ap,(0,BK));bp=tl.advance(bp,(BK,0))
  else:
   x=tl.load(A+i[:,None]*K+kk[None,:],(i[:,None]<M)&(kk[None,:]<K),0)
   w=tl.load(B+kk[:,None]*N+j[None,:],(kk[:,None]<K)&(j[None,:]<N),0)
  acc+=tl.dot(x,w,input_precision='ieee')
 tl.store(C+i[:,None]*N+j[None,:],acc,(i[:,None]<M)&(j[None,:]<N))

