from __future__ import annotations

import copy
import math
from textwrap import dedent
from typing import Any


def _reference(code: str) -> str:
    return dedent(code).strip() + "\n"


def _workload(
    prefix: str,
    index: int,
    axes: dict[str, int],
    scalar_inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    if scalar_inputs:
        for key, value in scalar_inputs.items():
            inputs[key] = {"type": "scalar", "value": value}
    return {
        "uuid": f"{prefix}-{index:04d}",
        "axes": axes,
        "inputs": inputs,
    }


_MATMUL_REF = _reference(
    """
    import torch

    def run(A, B):
        return torch.matmul(A, B)
    """
)

_BMM_REF = _reference(
    """
    import torch

    def run(A, B):
        return torch.bmm(A, B)
    """
)

_DROPOUT_REF = _reference(
    """
    import torch
    import torch.nn.functional as F

    def run(x, seed, p):
        torch.manual_seed(int(seed))
        return F.dropout(x, p=float(p), training=True, inplace=False)
    """
)

_FMHA_REF = _reference(
    """
    import torch
    import torch.nn.functional as F

    def run(q, k, v, sm_scale, is_causal):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=bool(is_causal),
            scale=float(sm_scale),
        )
    """
)

_FMHA_DQ_REF = _reference(
    """
    import torch
    import torch.nn.functional as F

    def run(q, k, v, dout, sm_scale, is_causal):
        q_ = q.detach().clone().requires_grad_(True)
        k_ = k.detach().clone().requires_grad_(True)
        v_ = v.detach().clone().requires_grad_(True)
        out = F.scaled_dot_product_attention(
            q_,
            k_,
            v_,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=bool(is_causal),
            scale=float(sm_scale),
        )
        out.backward(dout)
        return q_.grad
    """
)

_MLA_REF = _reference(
    """
    import torch

    def run(q, k, v, qpe, kpe, sm_scale, is_causal):
        qk = torch.matmul(q, k.transpose(2, 3))
        qk = qk + torch.matmul(qpe, kpe.transpose(2, 3))
        logits = qk.to(torch.float32) * float(sm_scale)
        if bool(is_causal):
            seq_len = logits.shape[-2]
            if seq_len > 1:
                mask = torch.triu(torch.ones(seq_len, seq_len, device=logits.device), diagonal=1).bool()
                logits = logits.masked_fill(mask, float("-inf"))
        probs = torch.softmax(logits, dim=-1).to(v.dtype)
        return torch.matmul(probs, v)
    """
)

_MLA_DECODING_REF = _reference(
    """
    import torch

    def run(q, qpe, kv, kpe, sm_scale):
        qk = torch.matmul(q, kv.transpose(1, 2)).to(torch.float32)
        qk = qk + torch.matmul(qpe, kpe.transpose(1, 2)).to(torch.float32)
        logits = qk * float(sm_scale)
        probs = torch.softmax(logits, dim=-1).to(q.dtype)
        return torch.matmul(probs, kv).to(q.dtype)
    """
)

_RMSNORM_REF = _reference(
    """
    import torch

    def run(hidden_states, weight, eps):
        variance = hidden_states.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + float(eps))
        return normalized.to(weight.dtype) * weight
    """
)

_RMSNORM_BWD_REF = _reference(
    """
    import torch

    def run(hidden_states, weight, dout, eps):
        x = hidden_states.detach().clone().requires_grad_(True)
        variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + float(eps))
        out = normalized.to(weight.dtype) * weight
        out.backward(dout)
        return x.grad
    """
)

_SOFTMAX_REF = _reference(
    """
    import torch

    def run(x):
        return torch.nn.functional.softmax(x, dim=-1)
    """
)

_LAYERNORM_REF = _reference(
    """
    import torch

    def run(x, weight, bias, eps):
        return torch.nn.functional.layer_norm(
            x,
            (x.shape[-1],),
            weight=weight,
            bias=bias,
            eps=float(eps),
        )
    """
)

_SILU_AND_MUL_REF = _reference(
    """
    import torch

    def run(x):
        hidden_size = x.shape[-1] // 2
        x1 = x[..., :hidden_size]
        x2 = x[..., hidden_size:]
        return torch.nn.functional.silu(x1) * x2
    """
)

_SILU_AND_MUL_BWD_REF = _reference(
    """
    import torch

    def run(x, dout):
        x_ = x.detach().clone().requires_grad_(True)
        hidden_size = x_.shape[-1] // 2
        x1 = x_[..., :hidden_size]
        x2 = x_[..., hidden_size:]
        out = torch.nn.functional.silu(x1) * x2
        out.backward(dout)
        return x_.grad
    """
)

_SWIGLU_REF = _reference(
    """
    import torch

    def run(a, b):
        return torch.nn.functional.silu(a) * b
    """
)

_SWIGLU_BWD_REF = _reference(
    """
    import torch

    def run(a, b, dout):
        a_ = a.detach().clone().requires_grad_(True)
        b_ = b.detach().clone().requires_grad_(True)
        out = torch.nn.functional.silu(a_) * b_
        out.backward(dout)
        return a_.grad
    """
)

_ADD_RMSNORM_REF = _reference(
    """
    import torch

    def run(x, y, weight, eps):
        added = x + y
        variance = added.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normalized = added * torch.rsqrt(variance + float(eps))
        return normalized.to(weight.dtype) * weight
    """
)

_FUSED_SWIGLU_MLP_REF = _reference(
    """
    import torch
    import torch.nn.functional as F

    def run(x, w_gate, w_up, w_down):
        gate = torch.matmul(x, w_gate)
        up = torch.matmul(x, w_up)
        hidden = F.silu(gate) * up
        return torch.matmul(hidden, w_down)
    """
)

_MHC_SINKHORN_REF = _reference(
    """
    import torch

    def run(y, n):
        n_int = int(n)
        y_out = y.clone()
        start = 2 * n_int
        end = start + n_int * n_int
        mat = y_out[:, start:end].to(torch.float32).reshape(-1, n_int, n_int)
        mat = torch.exp(mat)
        for _ in range(20):
            mat = mat / mat.sum(dim=2, keepdim=True)
            mat = mat / mat.sum(dim=1, keepdim=True)
        y_out[:, start:end] = mat.reshape(-1, n_int * n_int).to(y.dtype)
        return y_out
    """
)

_MHC_APPLY_RESIDUAL_REF = _reference(
    """
    import torch

    def run(x, f_out, y, n):
        n_int = int(n)
        batch, nC = x.shape
        c = nC // n_int
        x_view = x.view(batch, n_int, c)
        h_post = y[:, n_int : 2 * n_int]
        h_res = y[:, 2 * n_int : 2 * n_int + n_int * n_int].view(batch, n_int, n_int)
        x_res = torch.matmul(h_res, x_view)
        x_post = h_post.unsqueeze(-1) * f_out.unsqueeze(1)
        x_next = x_res + x_post
        return x_next.to(x.dtype).view(batch, nC)
    """
)


DEFINITIONS: dict[str, dict[str, Any]] = {
    "tilegym_matmul_bf16": {
        "name": "tilegym_matmul_bf16",
        "description": "TileGym matmul benchmark task (guided by bench_matrix_multiplication.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_matrix_multiplication.py",
        "axes": {"M": {"type": "var"}, "N": {"type": "var"}, "K": {"type": "var"}},
        "inputs": {
            "A": {"shape": ["M", "K"], "dtype": "bfloat16"},
            "B": {"shape": ["K", "N"], "dtype": "bfloat16"},
        },
        "outputs": {"C": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        "reference": _MATMUL_REF,
    },
    "tilegym_persistent_matmul_f16": {
        "name": "tilegym_persistent_matmul_f16",
        "description": "TileGym persistent matmul style task (guided by bench_persistent_matmul.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_persistent_matmul.py",
        "axes": {"M": {"type": "var"}, "N": {"type": "var"}, "K": {"type": "var"}},
        "inputs": {
            "A": {"shape": ["M", "K"], "dtype": "float16"},
            "B": {"shape": ["K", "N"], "dtype": "float16"},
        },
        "outputs": {"C": {"shape": ["M", "N"], "dtype": "float16"}},
        "reference": _MATMUL_REF,
    },
    "tilegym_bmm_f16": {
        "name": "tilegym_bmm_f16",
        "description": "TileGym batched matmul task (guided by bench_bmm.py, transpose_a=False, transpose_b=False).",
        "op_type": "tilegym",
        "source_benchmark": "bench_bmm.py",
        "axes": {"B": {"type": "var"}, "M": {"type": "var"}, "N": {"type": "var"}, "K": {"type": "var"}},
        "inputs": {
            "A": {"shape": ["B", "M", "K"], "dtype": "float16"},
            "B": {"shape": ["B", "K", "N"], "dtype": "float16"},
        },
        "outputs": {"C": {"shape": ["B", "M", "N"], "dtype": "float16"}},
        "reference": _BMM_REF,
    },
    "tilegym_dropout_f16": {
        "name": "tilegym_dropout_f16",
        "description": "TileGym dropout benchmark task (guided by bench_dropout.py, dtype=float16).",
        "op_type": "tilegym",
        "source_benchmark": "bench_dropout.py",
        "axes": {"M": {"type": "var"}},
        "inputs": {
            "x": {"shape": ["M"], "dtype": "float16"},
            "seed": {"shape": None, "dtype": "int64"},
            "p": {"shape": None, "dtype": "float32"},
        },
        "outputs": {"y": {"shape": ["M"], "dtype": "float16"}},
        "reference": _DROPOUT_REF,
    },
    "tilegym_fused_attention_f16": {
        "name": "tilegym_fused_attention_f16",
        "description": "TileGym fused attention forward task (guided by bench_fused_attention.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_fused_attention.py",
        "axes": {
            "B": {"type": "const", "value": 4},
            "H": {"type": "const", "value": 16},
            "S": {"type": "var"},
            "D": {"type": "const", "value": 128},
        },
        "inputs": {
            "q": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "k": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "v": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "sm_scale": {"shape": None, "dtype": "float32"},
            "is_causal": {"shape": None, "dtype": "bool"},
        },
        "outputs": {"output": {"shape": ["B", "H", "S", "D"], "dtype": "float16"}},
        "reference": _FMHA_REF,
    },
    "tilegym_attention_backward_f16": {
        "name": "tilegym_attention_backward_f16",
        "description": "TileGym fused attention backward-style task returning dq only (guided by bench_attention_backward.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_attention_backward.py",
        "axes": {
            "B": {"type": "const", "value": 2},
            "H": {"type": "const", "value": 8},
            "S": {"type": "var"},
            "D": {"type": "const", "value": 64},
        },
        "inputs": {
            "q": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "k": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "v": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "dout": {"shape": ["B", "H", "S", "D"], "dtype": "float16"},
            "sm_scale": {"shape": None, "dtype": "float32"},
            "is_causal": {"shape": None, "dtype": "bool"},
        },
        "outputs": {"dq": {"shape": ["B", "H", "S", "D"], "dtype": "float16"}},
        "reference": _FMHA_DQ_REF,
    },
    "tilegym_mla_bf16": {
        "name": "tilegym_mla_bf16",
        "description": "TileGym MLA attention task (guided by bench_mla.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_mla.py",
        "axes": {
            "B": {"type": "const", "value": 2},
            "H": {"type": "const", "value": 8},
            "S": {"type": "var"},
            "D": {"type": "const", "value": 128},
            "P": {"type": "const", "value": 64},
        },
        "inputs": {
            "q": {"shape": ["B", "H", "S", "D"], "dtype": "bfloat16"},
            "k": {"shape": ["B", "H", "S", "D"], "dtype": "bfloat16"},
            "v": {"shape": ["B", "H", "S", "D"], "dtype": "bfloat16"},
            "qpe": {"shape": ["B", "H", "S", "P"], "dtype": "bfloat16"},
            "kpe": {"shape": ["B", 1, "S", "P"], "dtype": "bfloat16"},
            "sm_scale": {"shape": None, "dtype": "float32"},
            "is_causal": {"shape": None, "dtype": "bool"},
        },
        "outputs": {"output": {"shape": ["B", "H", "S", "D"], "dtype": "bfloat16"}},
        "reference": _MLA_REF,
    },
    "tilegym_mla_decoding_f16": {
        "name": "tilegym_mla_decoding_f16",
        "description": "TileGym MLA decoding task (guided by bench_mla_decoding.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_mla_decoding.py",
        "axes": {
            "B": {"type": "const", "value": 1},
            "H": {"type": "const", "value": 16},
            "T": {"type": "var"},
            "D": {"type": "const", "value": 128},
            "P": {"type": "const", "value": 64},
        },
        "inputs": {
            "q": {"shape": ["B", "H", "D"], "dtype": "float16"},
            "qpe": {"shape": ["B", "H", "P"], "dtype": "float16"},
            "kv": {"shape": ["B", "T", "D"], "dtype": "float16"},
            "kpe": {"shape": ["B", "T", "P"], "dtype": "float16"},
            "sm_scale": {"shape": None, "dtype": "float32"},
        },
        "outputs": {"output": {"shape": ["B", "H", "D"], "dtype": "float16"}},
        "reference": _MLA_DECODING_REF,
    },
    "tilegym_rmsnorm_bf16": {
        "name": "tilegym_rmsnorm_bf16",
        "description": "TileGym RMSNorm benchmark task (guided by bench_rmsnorm.py, dtype=bfloat16).",
        "op_type": "tilegym",
        "source_benchmark": "bench_rmsnorm.py",
        "axes": {"M": {"type": "const", "value": 4096}, "N": {"type": "var"}},
        "inputs": {
            "hidden_states": {"shape": ["M", "N"], "dtype": "bfloat16"},
            "weight": {"shape": ["N"], "dtype": "bfloat16"},
            "eps": {"shape": None, "dtype": "float32"},
        },
        "outputs": {"output": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        "reference": _RMSNORM_REF,
    },
    "tilegym_rmsnorm_backward_bf16": {
        "name": "tilegym_rmsnorm_backward_bf16",
        "description": "TileGym RMSNorm backward-style task returning dx only (guided by experimental/bench_rmsnorm_backward.py).",
        "op_type": "tilegym",
        "source_benchmark": "experimental/bench_rmsnorm_backward.py",
        "axes": {"M": {"type": "const", "value": 4096}, "N": {"type": "var"}},
        "inputs": {
            "hidden_states": {"shape": ["M", "N"], "dtype": "bfloat16"},
            "weight": {"shape": ["N"], "dtype": "bfloat16"},
            "dout": {"shape": ["M", "N"], "dtype": "bfloat16"},
            "eps": {"shape": None, "dtype": "float32"},
        },
        "outputs": {"dx": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        "reference": _RMSNORM_BWD_REF,
    },
    "tilegym_layernorm_f16": {
        "name": "tilegym_layernorm_f16",
        "description": "TileGym LayerNorm benchmark task (guided by bench_layernorm.py, dtype=float16).",
        "op_type": "tilegym",
        "source_benchmark": "bench_layernorm.py",
        "axes": {"M": {"type": "const", "value": 4096}, "N": {"type": "var"}},
        "inputs": {
            "x": {"shape": ["M", "N"], "dtype": "float16"},
            "weight": {"shape": ["N"], "dtype": "float16"},
            "bias": {"shape": ["N"], "dtype": "float16"},
            "eps": {"shape": None, "dtype": "float32"},
        },
        "outputs": {"output": {"shape": ["M", "N"], "dtype": "float16"}},
        "reference": _LAYERNORM_REF,
    },
    "tilegym_mix_add_rmsnorm_bf16": {
        "name": "tilegym_mix_add_rmsnorm_bf16",
        "description": "TileGym mixed add + RMSNorm pattern (guided by bench_mix_triton_cutile.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_mix_triton_cutile.py",
        "axes": {"M": {"type": "const", "value": 4096}, "N": {"type": "var"}},
        "inputs": {
            "x": {"shape": ["M", "N"], "dtype": "bfloat16"},
            "y": {"shape": ["M", "N"], "dtype": "bfloat16"},
            "weight": {"shape": ["N"], "dtype": "bfloat16"},
            "eps": {"shape": None, "dtype": "float32"},
        },
        "outputs": {"output": {"shape": ["M", "N"], "dtype": "bfloat16"}},
        "reference": _ADD_RMSNORM_REF,
    },
    "tilegym_softmax_f32": {
        "name": "tilegym_softmax_f32",
        "description": "TileGym softmax benchmark task (guided by bench_softmax.py, dtype=float32).",
        "op_type": "tilegym",
        "source_benchmark": "bench_softmax.py",
        "axes": {"M": {"type": "const", "value": 4096}, "N": {"type": "var"}},
        "inputs": {"x": {"shape": ["M", "N"], "dtype": "float32"}},
        "outputs": {"y": {"shape": ["M", "N"], "dtype": "float32"}},
        "reference": _SOFTMAX_REF,
    },
    "tilegym_silu_and_mul_bf16": {
        "name": "tilegym_silu_and_mul_bf16",
        "description": "TileGym silu_and_mul benchmark task (guided by bench_silu_and_mul.py, dtype=bfloat16).",
        "op_type": "tilegym",
        "source_benchmark": "bench_silu_and_mul.py",
        "axes": {"M": {"type": "var"}, "H": {"type": "var"}, "X": {"type": "var"}},
        "inputs": {"x": {"shape": ["M", "X"], "dtype": "bfloat16"}},
        "outputs": {"output": {"shape": ["M", "H"], "dtype": "bfloat16"}},
        "reference": _SILU_AND_MUL_REF,
    },
    "tilegym_silu_and_mul_backward_bf16": {
        "name": "tilegym_silu_and_mul_backward_bf16",
        "description": "TileGym silu_and_mul backward-style task returning dx only (guided by bench_silu_and_mul_backward.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_silu_and_mul_backward.py",
        "axes": {"M": {"type": "var"}, "H": {"type": "var"}, "X": {"type": "var"}},
        "inputs": {
            "x": {"shape": ["M", "X"], "dtype": "bfloat16"},
            "dout": {"shape": ["M", "H"], "dtype": "bfloat16"},
        },
        "outputs": {"dx": {"shape": ["M", "X"], "dtype": "bfloat16"}},
        "reference": _SILU_AND_MUL_BWD_REF,
    },
    "tilegym_swiglu_bf16": {
        "name": "tilegym_swiglu_bf16",
        "description": "TileGym swiglu benchmark task (guided by bench_swiglu.py, dtype=bfloat16).",
        "op_type": "tilegym",
        "source_benchmark": "bench_swiglu.py",
        "axes": {"M": {"type": "var"}, "H": {"type": "var"}},
        "inputs": {
            "a": {"shape": ["M", "H"], "dtype": "bfloat16"},
            "b": {"shape": ["M", "H"], "dtype": "bfloat16"},
        },
        "outputs": {"output": {"shape": ["M", "H"], "dtype": "bfloat16"}},
        "reference": _SWIGLU_REF,
    },
    "tilegym_swiglu_backward_bf16": {
        "name": "tilegym_swiglu_backward_bf16",
        "description": "TileGym swiglu backward-style task returning da only (guided by bench_swiglu_backward.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_swiglu_backward.py",
        "axes": {"M": {"type": "var"}, "H": {"type": "var"}},
        "inputs": {
            "a": {"shape": ["M", "H"], "dtype": "bfloat16"},
            "b": {"shape": ["M", "H"], "dtype": "bfloat16"},
            "dout": {"shape": ["M", "H"], "dtype": "bfloat16"},
        },
        "outputs": {"da": {"shape": ["M", "H"], "dtype": "bfloat16"}},
        "reference": _SWIGLU_BWD_REF,
    },
    "tilegym_fused_swiglu_mlp_bf16": {
        "name": "tilegym_fused_swiglu_mlp_bf16",
        "description": "TileGym fused SwiGLU MLP forward task (guided by bench_fused_swiglu_mlp.py).",
        "op_type": "tilegym",
        "source_benchmark": "bench_fused_swiglu_mlp.py",
        "axes": {"B": {"type": "var"}, "S": {"type": "var"}, "H": {"type": "var"}, "I": {"type": "var"}},
        "inputs": {
            "x": {"shape": ["B", "S", "H"], "dtype": "bfloat16"},
            "w_gate": {"shape": ["H", "I"], "dtype": "bfloat16"},
            "w_up": {"shape": ["H", "I"], "dtype": "bfloat16"},
            "w_down": {"shape": ["I", "H"], "dtype": "bfloat16"},
        },
        "outputs": {"output": {"shape": ["B", "S", "H"], "dtype": "bfloat16"}},
        "reference": _FUSED_SWIGLU_MLP_REF,
    },
    "tilegym_mhc_sinkhorn_f32": {
        "name": "tilegym_mhc_sinkhorn_f32",
        "description": "TileGym experimental MHC sinkhorn task (guided by experimental/bench_mhc.py).",
        "op_type": "tilegym",
        "source_benchmark": "experimental/bench_mhc.py",
        "axes": {"M": {"type": "var"}, "N": {"type": "var"}},
        "inputs": {"y": {"shape": ["M", "N"], "dtype": "float32"}, "n": {"shape": None, "dtype": "int32"}},
        "outputs": {"y_out": {"shape": ["M", "N"], "dtype": "float32"}},
        "reference": _MHC_SINKHORN_REF,
    },
    "tilegym_mhc_apply_residual_f32": {
        "name": "tilegym_mhc_apply_residual_f32",
        "description": "TileGym experimental MHC apply_residual task (guided by experimental/bench_mhc.py).",
        "op_type": "tilegym",
        "source_benchmark": "experimental/bench_mhc.py",
        "axes": {"M": {"type": "var"}, "C": {"type": "var"}, "NC": {"type": "var"}, "ON": {"type": "var"}},
        "inputs": {
            "x": {"shape": ["M", "NC"], "dtype": "float32"},
            "f_out": {"shape": ["M", "C"], "dtype": "float32"},
            "y": {"shape": ["M", "ON"], "dtype": "float32"},
            "n": {"shape": None, "dtype": "int32"},
        },
        "outputs": {"x_next": {"shape": ["M", "NC"], "dtype": "float32"}},
        "reference": _MHC_APPLY_RESIDUAL_REF,
    },
}


_SCALE_MLA = 1.0 / math.sqrt(128 + 64)

WORKLOADS_BY_DEFINITION: dict[str, list[dict[str, Any]]] = {
    "tilegym_matmul_bf16": [
        _workload("matmul", 1, {"M": 1024, "N": 1024, "K": 1024}),
        _workload("matmul", 2, {"M": 2048, "N": 2048, "K": 2048}),
        _workload("matmul", 3, {"M": 4096, "N": 4096, "K": 4096}),
        _workload("matmul", 4, {"M": 8192, "N": 8192, "K": 8192}),
        _workload("matmul", 5, {"M": 16384, "N": 16384, "K": 16384}),
    ],
    "tilegym_persistent_matmul_f16": [
        _workload("persistent_matmul", 1, {"M": 1024, "N": 1024, "K": 1024}),
        _workload("persistent_matmul", 2, {"M": 2048, "N": 2048, "K": 2048}),
        _workload("persistent_matmul", 3, {"M": 4096, "N": 4096, "K": 4096}),
        _workload("persistent_matmul", 4, {"M": 8192, "N": 8192, "K": 8192}),
    ],
    "tilegym_bmm_f16": [
        _workload("bmm", 1, {"B": 2, "M": 1024, "N": 1024, "K": 1024}),
        _workload("bmm", 2, {"B": 2, "M": 2048, "N": 2048, "K": 2048}),
        _workload("bmm", 3, {"B": 2, "M": 4096, "N": 4096, "K": 4096}),
        _workload("bmm", 4, {"B": 8, "M": 1024, "N": 1024, "K": 1024}),
        _workload("bmm", 5, {"B": 8, "M": 2048, "N": 2048, "K": 2048}),
        _workload("bmm", 6, {"B": 8, "M": 4096, "N": 4096, "K": 4096}),
    ],
    "tilegym_dropout_f16": [
        _workload("dropout", 1, {"M": 262144}, {"seed": 101, "p": 0.5}),
        _workload("dropout", 2, {"M": 524288}, {"seed": 102, "p": 0.5}),
        _workload("dropout", 3, {"M": 1048576}, {"seed": 103, "p": 0.5}),
        _workload("dropout", 4, {"M": 2097152}, {"seed": 104, "p": 0.5}),
    ],
    "tilegym_fused_attention_f16": [
        _workload("fmha", 1, {"B": 4, "H": 16, "S": 128, "D": 128}, {"sm_scale": 1.0 / math.sqrt(128), "is_causal": True}),
        _workload("fmha", 2, {"B": 4, "H": 16, "S": 256, "D": 128}, {"sm_scale": 1.0 / math.sqrt(128), "is_causal": True}),
        _workload("fmha", 3, {"B": 4, "H": 16, "S": 512, "D": 128}, {"sm_scale": 1.0 / math.sqrt(128), "is_causal": True}),
        _workload("fmha", 4, {"B": 4, "H": 16, "S": 512, "D": 128}, {"sm_scale": 1.0 / math.sqrt(128), "is_causal": False}),
    ],
    "tilegym_attention_backward_f16": [
        _workload("fmha_bwd", 1, {"B": 2, "H": 8, "S": 64, "D": 64}, {"sm_scale": 1.0 / math.sqrt(64), "is_causal": True}),
        _workload("fmha_bwd", 2, {"B": 2, "H": 8, "S": 128, "D": 64}, {"sm_scale": 1.0 / math.sqrt(64), "is_causal": True}),
        _workload("fmha_bwd", 3, {"B": 2, "H": 8, "S": 256, "D": 64}, {"sm_scale": 1.0 / math.sqrt(64), "is_causal": True}),
    ],
    "tilegym_mla_bf16": [
        _workload("mla", 1, {"B": 2, "H": 8, "S": 64, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA, "is_causal": True}),
        _workload("mla", 2, {"B": 2, "H": 8, "S": 128, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA, "is_causal": True}),
        _workload("mla", 3, {"B": 2, "H": 8, "S": 256, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA, "is_causal": True}),
    ],
    "tilegym_mla_decoding_f16": [
        _workload("mla_decoding", 1, {"B": 1, "H": 16, "T": 256, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA}),
        _workload("mla_decoding", 2, {"B": 1, "H": 16, "T": 512, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA}),
        _workload("mla_decoding", 3, {"B": 1, "H": 16, "T": 1024, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA}),
        _workload("mla_decoding", 4, {"B": 1, "H": 16, "T": 2048, "D": 128, "P": 64}, {"sm_scale": _SCALE_MLA}),
    ],
    "tilegym_rmsnorm_bf16": [
        _workload("rmsnorm", 1, {"M": 4096, "N": 1024}, {"eps": 1e-5}),
        _workload("rmsnorm", 2, {"M": 4096, "N": 2048}, {"eps": 1e-5}),
        _workload("rmsnorm", 3, {"M": 4096, "N": 4096}, {"eps": 1e-5}),
        _workload("rmsnorm", 4, {"M": 4096, "N": 8192}, {"eps": 1e-5}),
        _workload("rmsnorm", 5, {"M": 4096, "N": 16384}, {"eps": 1e-5}),
    ],
    "tilegym_rmsnorm_backward_bf16": [
        _workload("rmsnorm_bwd", 1, {"M": 4096, "N": 1024}, {"eps": 1e-5}),
        _workload("rmsnorm_bwd", 2, {"M": 4096, "N": 2048}, {"eps": 1e-5}),
        _workload("rmsnorm_bwd", 3, {"M": 4096, "N": 4096}, {"eps": 1e-5}),
        _workload("rmsnorm_bwd", 4, {"M": 4096, "N": 8192}, {"eps": 1e-5}),
    ],
    "tilegym_layernorm_f16": [
        _workload("layernorm", 1, {"M": 4096, "N": 256}, {"eps": 1e-5}),
        _workload("layernorm", 2, {"M": 4096, "N": 1024}, {"eps": 1e-5}),
        _workload("layernorm", 3, {"M": 4096, "N": 2048}, {"eps": 1e-5}),
        _workload("layernorm", 4, {"M": 4096, "N": 4096}, {"eps": 1e-5}),
        _workload("layernorm", 5, {"M": 4096, "N": 8192}, {"eps": 1e-5}),
        _workload("layernorm", 6, {"M": 4096, "N": 16384}, {"eps": 1e-5}),
    ],
    "tilegym_mix_add_rmsnorm_bf16": [
        _workload("mix_add_rmsnorm", 1, {"M": 4096, "N": 1024}, {"eps": 1e-5}),
        _workload("mix_add_rmsnorm", 2, {"M": 4096, "N": 2048}, {"eps": 1e-5}),
        _workload("mix_add_rmsnorm", 3, {"M": 4096, "N": 4096}, {"eps": 1e-5}),
        _workload("mix_add_rmsnorm", 4, {"M": 4096, "N": 8192}, {"eps": 1e-5}),
    ],
    "tilegym_softmax_f32": [
        _workload("softmax", 1, {"M": 4096, "N": 1024}),
        _workload("softmax", 2, {"M": 4096, "N": 2048}),
        _workload("softmax", 3, {"M": 4096, "N": 4096}),
        _workload("softmax", 4, {"M": 4096, "N": 8192}),
        _workload("softmax", 5, {"M": 4096, "N": 16384}),
    ],
    "tilegym_silu_and_mul_bf16": [
        _workload("silu_and_mul", 1, {"M": 1024, "H": 2048, "X": 4096}),
        _workload("silu_and_mul", 2, {"M": 2048, "H": 2048, "X": 4096}),
        _workload("silu_and_mul", 3, {"M": 4096, "H": 4096, "X": 8192}),
        _workload("silu_and_mul", 4, {"M": 8192, "H": 4096, "X": 8192}),
        _workload("silu_and_mul", 5, {"M": 16384, "H": 11008, "X": 22016}),
    ],
    "tilegym_silu_and_mul_backward_bf16": [
        _workload("silu_and_mul_bwd", 1, {"M": 1024, "H": 2048, "X": 4096}),
        _workload("silu_and_mul_bwd", 2, {"M": 2048, "H": 2048, "X": 4096}),
        _workload("silu_and_mul_bwd", 3, {"M": 4096, "H": 4096, "X": 8192}),
        _workload("silu_and_mul_bwd", 4, {"M": 4096, "H": 11008, "X": 22016}),
    ],
    "tilegym_swiglu_bf16": [
        _workload("swiglu", 1, {"M": 1024, "H": 2048}),
        _workload("swiglu", 2, {"M": 2048, "H": 2048}),
        _workload("swiglu", 3, {"M": 4096, "H": 4096}),
        _workload("swiglu", 4, {"M": 8192, "H": 4096}),
        _workload("swiglu", 5, {"M": 16384, "H": 4096}),
    ],
    "tilegym_swiglu_backward_bf16": [
        _workload("swiglu_bwd", 1, {"M": 1024, "H": 2048}),
        _workload("swiglu_bwd", 2, {"M": 2048, "H": 2048}),
        _workload("swiglu_bwd", 3, {"M": 4096, "H": 4096}),
        _workload("swiglu_bwd", 4, {"M": 8192, "H": 4096}),
    ],
    "tilegym_fused_swiglu_mlp_bf16": [
        _workload("fused_swiglu_mlp", 1, {"B": 1, "S": 64, "H": 2048, "I": 4096}),
        _workload("fused_swiglu_mlp", 2, {"B": 1, "S": 128, "H": 2048, "I": 4096}),
        _workload("fused_swiglu_mlp", 3, {"B": 2, "S": 64, "H": 4096, "I": 8192}),
        _workload("fused_swiglu_mlp", 4, {"B": 2, "S": 128, "H": 4096, "I": 8192}),
    ],
    "tilegym_mhc_sinkhorn_f32": [
        _workload("mhc_sinkhorn", 1, {"M": 2048, "N": 24}, {"n": 4}),
        _workload("mhc_sinkhorn", 2, {"M": 4096, "N": 24}, {"n": 4}),
        _workload("mhc_sinkhorn", 3, {"M": 8192, "N": 24}, {"n": 4}),
    ],
    "tilegym_mhc_apply_residual_f32": [
        _workload("mhc_apply_residual", 1, {"M": 2048, "C": 512, "NC": 2048, "ON": 24}, {"n": 4}),
        _workload("mhc_apply_residual", 2, {"M": 4096, "C": 512, "NC": 2048, "ON": 24}, {"n": 4}),
        _workload("mhc_apply_residual", 3, {"M": 8192, "C": 512, "NC": 2048, "ON": 24}, {"n": 4}),
    ],
}


def load_catalog() -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    return copy.deepcopy(DEFINITIONS), copy.deepcopy(WORKLOADS_BY_DEFINITION)
