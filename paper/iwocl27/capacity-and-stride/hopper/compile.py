import json
import os
from pathlib import Path
import re
import subprocess
import sys
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cuda'))
from kernel import mm

mode = 'warp' if os.environ['DISABLE_MMA_V3']=='1' else 'warpgroup'
arch=int(os.environ.get('COMPILE_ARCH','90'))
for stages in (1,3):
    root = Path(f'{mode}-{stages}' if arch==90 else f'sm{arch}-{mode}-{stages}')
    root.mkdir(exist_ok=True)
    constants = dict(M=1024,N=1024,K=1024,BLOCK_POINTERS=False,BM=64,BN=64,BK=32)
    sig = dict(A='*fp16',B='*fp16',C='*fp32',**dict.fromkeys(constants,'constexpr'))
    src=ASTSource(mm,sig,constants,attrs={(0,):[['tt.divisibility',16]],(1,):[['tt.divisibility',16]],(2,):[['tt.divisibility',16]]})
    binary=triton.compile(src,target=GPUTarget('cuda',arch,32),options=dict(num_stages=stages,num_warps=4))
    assert binary.metadata.global_scratch_size == 0
    (root/'config.json').write_text(json.dumps(dict(arch=arch, shared=binary.metadata.shared,mode=mode,stages=stages)))
    (root/'kernel.cubin').write_bytes(binary.asm['cubin'])
    (root/'kernel.ptx').write_text(binary.asm['ptx'])
    sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',root/'kernel.cubin'],text=True)
    (root/'kernel.sass').write_text(sass)
    counts={s:len(re.findall(r'\b'+s+r'\b',sass)) for s in ('HMMA','HGMMA','LDGSTS','UTMALDG','LDG')}
    print(mode,stages,binary.metadata.shared,counts,flush=True)
