import os
import torch
from torch import nn
import triton
import triton.language as tl


class TorchRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["N"],
)
@triton.jit
def _fused_add_rmsnorm_kernel(
    X_ptr,
    R_ptr,
    Y_ptr,
    W_ptr,
    stride_x,
    stride_r,
    stride_y,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x_ptrs = X_ptr + row_idx * stride_x + cols
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    r_ptrs = R_ptr + row_idx * stride_r + cols
    r = tl.load(r_ptrs, mask=mask, other=0.0).to(tl.float32)
    x = x + r
    tl.store(r_ptrs, x.to(R_ptr.dtype.element_ty), mask=mask)

    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd * w).to(Y_ptr.dtype.element_ty)
    y_ptrs = Y_ptr + row_idx * stride_y + cols
    tl.store(y_ptrs, y, mask=mask)


class TritonRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)

        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.contiguous().view(-1, N)
        r_2d = residual.contiguous().view(-1, N)
        M = x_2d.shape[0]
        y = torch.empty_like(x_2d)

        BLOCK_SIZE = triton.next_power_of_2(N)

        _fused_add_rmsnorm_kernel[(M,)](
            x_2d,
            r_2d,
            y,
            self.weight,
            x_2d.stride(0),
            r_2d.stride(0),
            y.stride(0),
            N=N,
            eps=self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y.view(orig_shape), r_2d.view(orig_shape)


# 通过环境变量动态路由：默认使用手写 Triton，设置 USE_TORCH_COMPILE=1 时切回原版
if os.getenv("USE_TORCH_COMPILE", "0") == "1":
    RMSNorm = TorchRMSNorm
else:
    RMSNorm = TritonRMSNorm

