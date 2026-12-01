import torch, triton  
from nanovllm.layers.layernorm import RMSNorm  
from nanovllm.layers.activation import SiluAndMul  
from nanovllm.layers.rotary_embedding import get_rope  
from nanovllm.layers.sampler import Sampler  
  
PEAK_BW_GBPS = 204.8  
M, H, INTER, HEADS, HEAD_DIM, VOCAB = 4096, 2048, 6144, 16, 128, 151936  
  
norm = RMSNorm(H, eps=1e-6).cuda().to(torch.bfloat16)  
qnorm = RMSNorm(HEAD_DIM, eps=1e-6).cuda().to(torch.bfloat16)  
act = SiluAndMul().cuda()  
rope = get_rope(HEAD_DIM, HEAD_DIM, 32768, 1e6).cuda()  
sampler = Sampler().cuda()  
  
x   = torch.full((M, H), 1e-4, dtype=torch.bfloat16, device="cuda")  
res = torch.full((M, H), 1e-4, dtype=torch.bfloat16, device="cuda")  
qk  = torch.randn(M, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")  
pos = torch.arange(M, device="cuda")  
gu  = torch.randn(M, 2*INTER, dtype=torch.bfloat16, device="cuda")  
logits = torch.randn(M, VOCAB, dtype=torch.bfloat16, device="cuda")  
temp = torch.ones(M, dtype=torch.float32, device="cuda")  
  
CASES = [  
    # 名字,            callable,                        理论字节数  
    ("add_rms",  lambda: norm(x, res),            8 * M * H),  
    ("rms",      lambda: qnorm(qk),               4 * M * HEADS * HEAD_DIM),  
    ("silu_mul", lambda: act(gu),                 6 * M * INTER),  
    ("rope",     lambda: rope(pos, qk, qk),       8 * M * HEADS * HEAD_DIM),  
    ("sampler",  lambda: sampler(logits, temp),   6 * M * VOCAB),  
]  
  
for name, fn, nbytes in CASES:  
    ms = triton.testing.do_bench(fn)  
    bw = nbytes / (ms * 1e-3) / 1e9  
    print(f"[{name:8s}] {ms*1000:7.1f} us | {bw:6.1f} GB/s | {bw/PEAK_BW_GBPS*100:.1f}%")

# 核级
# python do_bench.py

