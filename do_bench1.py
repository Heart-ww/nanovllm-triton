import torch
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.sampler import Sampler

PEAK_BW_GBPS = 204.8
M = 4096          # Prefill 序列长度
B = 8             # 真实推理并发 Batch Size（用于 Sampler）
H = 2048          # Qwen3-1.7B hidden_size
INTER = 6144      # Qwen3-1.7B intermediate_size
Q_HEADS = 16      # Qwen3-1.7B num_attention_heads
KV_HEADS = 8      # Qwen3-1.7B num_key_value_heads (GQA)
HEAD_DIM = 128    # Qwen3-1.7B head_dim
VOCAB = 151936    # Qwen3-1.7B vocab_size

norm    = RMSNorm(H, eps=1e-6).cuda().to(torch.bfloat16)
qnorm   = RMSNorm(HEAD_DIM, eps=1e-6).cuda().to(torch.bfloat16)
act     = SiluAndMul().cuda()
rope    = get_rope(HEAD_DIM, HEAD_DIM, 32768, 1e6).cuda()
sampler = Sampler().cuda()

# 构造各算子独立输入张量（使用 1e-4 防止原地累加溢出，避免 clone() 干扰）
x      = torch.full((M, H), 1e-4, dtype=torch.bfloat16, device="cuda")
res    = torch.full((M, H), 1e-4, dtype=torch.bfloat16, device="cuda")
q      = torch.randn(M, Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
k      = torch.randn(M, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
pos    = torch.arange(M, device="cuda")
gu     = torch.randn(M, 2 * INTER, dtype=torch.bfloat16, device="cuda")
logits = torch.randn(B, VOCAB, dtype=torch.bfloat16, device="cuda")
temp   = torch.ones(B, dtype=torch.float32, device="cuda")

CASES = [
    # 算子名,         调用闭包,                       算法理论最小读写字节数
    ("add_rms",   lambda: norm(x, res),           8 * M * H),
    ("q_norm",    lambda: qnorm(q),               4 * M * Q_HEADS * HEAD_DIM),
    ("silu_mul",  lambda: act(gu),                6 * M * INTER),
    ("rope",      lambda: rope(pos, q, k),        4 * M * (Q_HEADS + KV_HEADS) * HEAD_DIM),
    ("sampler",   lambda: sampler(logits, temp),  2 * B * VOCAB),
]

N = 200
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

for name, fn, nbytes in CASES:
    for _ in range(50):          # 充分预热（覆盖 Triton autotune 与 TorchInductor 编译）
        fn()
    torch.cuda.synchronize()

    start_event.record()
    for _ in range(N):
        fn()
    end_event.record()
    torch.cuda.synchronize()

    ms = start_event.elapsed_time(end_event) / N
    bw = nbytes / (ms * 1e-3) / 1e9
    print(f"[{name:8s}] {ms*1000:7.1f} us | {bw:6.1f} GB/s | {bw/PEAK_BW_GBPS*100:.1f}%")



# sudo jetson_clocks
#算子级
#USE_TORCH_COMPILE=1 python do_bench1.py
