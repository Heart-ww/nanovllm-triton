import torch  
from nanovllm.layers.layernorm import RMSNorm  
from nanovllm.layers.activation import SiluAndMul  
from nanovllm.layers.rotary_embedding import get_rope, fused_qk_norm_rope  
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
knorm   = RMSNorm(HEAD_DIM, eps=1e-6).cuda().to(torch.bfloat16)  # 独立实例，对齐 qwen3.py:68-70  
act     = SiluAndMul().cuda()  
rope    = get_rope(HEAD_DIM, HEAD_DIM, 32768, 1e6).cuda()  
sampler = Sampler().cuda()  
  
# 构造各算子独立输入张量  
x      = torch.full((M, H), 1e-4, dtype=torch.bfloat16, device="cuda")  
res    = torch.full((M, H), 1e-4, dtype=torch.bfloat16, device="cuda")  
q      = torch.randn(M, Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")  
k      = torch.randn(M, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")  
pos    = torch.arange(M, device="cuda")  
gu     = torch.randn(M, 2 * INTER, dtype=torch.bfloat16, device="cuda")  
logits = torch.randn(B, VOCAB, dtype=torch.bfloat16, device="cuda")  
temp   = torch.ones(B, dtype=torch.float32, device="cuda")  
  
# ---- 数值校验：fused vs 原三次调用链路 ----  
q_ref, k_ref = rope(pos, qnorm(q), knorm(k))  
q_new, k_new = fused_qk_norm_rope(pos, q, k, qnorm.weight, knorm.weight,  
                                  rope.cos_sin_cache, qnorm.eps)  
print(f"Q max diff: {(q_new - q_ref).abs().max().item()}")  
print(f"K max diff: {(k_new - k_ref).abs().max().item()}")  
  
CASES = [  
    # 算子名,         调用闭包,                       算法理论最小读写字节数  
    ("add_rms",   lambda: norm(x, res),           8 * M * H),  
    ("q_norm",    lambda: qnorm(q),               4 * M * Q_HEADS * HEAD_DIM),  
    ("k_norm",    lambda: knorm(k),               4 * M * KV_HEADS * HEAD_DIM),  
    ("rope",      lambda: rope(pos, q, k),        4 * M * (Q_HEADS + KV_HEADS) * HEAD_DIM),  
    ("silu_mul",  lambda: act(gu),                6 * M * INTER),  
    ("sampler",   lambda: sampler(logits, temp),  2 * B * VOCAB),  
    # 基线：三次调用同一计时区间（qwen3.py:82-85 的真实链路）  
    ("3call_seq", lambda: rope(pos, qnorm(q), knorm(k)),  
                  8 * M * (Q_HEADS + KV_HEADS) * HEAD_DIM),  # norm 写+rope 读+rope 写，近似  
    # 融合 kernel：读 q,k + cos_sin + 写 q,k 一遍  
    ("fused",     lambda: fused_qk_norm_rope(pos, q, k, qnorm.weight, knorm.weight,  
                                             rope.cos_sin_cache, qnorm.eps),  
                  4 * M * (Q_HEADS + KV_HEADS) * HEAD_DIM + M * HEAD_DIM * 4),  
]  
  
N = 200  
start_event = torch.cuda.Event(enable_timing=True)  
end_event = torch.cuda.Event(enable_timing=True)  
  
results = {}  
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
    results[name] = ms  
    bw = nbytes / (ms * 1e-3) / 1e9  
    print(f"[{name:8s}] {ms*1000:7.1f} us | {bw:6.1f} GB/s | {bw/PEAK_BW_GBPS*100:.1f}%")  
  
# ---- 汇总对比 ----  
sum3 = results["q_norm"] + results["k_norm"] + results["rope"]  
print(f"\nq_norm+k_norm+rope 分项相加 : {sum3*1000:.1f} us")  
print(f"3call_seq 序列实测          : {results['3call_seq']*1000:.1f} us")  
print(f"fused 单次                  : {results['fused']*1000:.1f} us")  
print(f"提速（vs 分项相加）         : {sum3/results['fused']:.2f}x")  
print(f"提速（vs 3call_seq）        : {results['3call_seq']/results['fused']:.2f}x")