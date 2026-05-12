import math
import torch
import torch.nn.functional as F
import sys
import os
sys.path.insert(0, "./flash_attn/cute")

os.environ["FLASH_ATTENTION_FAKE_TENSOR"] = "1"
os.environ["FLASH_ATTENTION_ARCH"] = "100"

from interface import flash_attn_func, flash_attn_varlen_func

def test_attention_correctness(batch_size, num_heads, seqlen_q, seqlen_k, head_dim, head_dim_v=None, var_len=False, dtype=torch.bfloat16):
    print(f"\n--- Testing {'VarLen ' if var_len else ''}Attention: hd={head_dim}, hdv={head_dim_v or head_dim}, {seqlen_q}x{seqlen_k} ---")

    if head_dim_v is None:
        head_dim_v = head_dim

    device = "cpu"

    if var_len:
        # Construct varying length sequences for test
        seqlens_q = [seqlen_q // 2, seqlen_q]
        seqlens_k = [seqlen_k // 2, seqlen_k]

        total_q = sum(seqlens_q)
        total_k = sum(seqlens_k)

        cu_seqlens_q = torch.tensor([0] + [sum(seqlens_q[:i+1]) for i in range(len(seqlens_q))], dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor([0] + [sum(seqlens_k[:i+1]) for i in range(len(seqlens_k))], dtype=torch.int32, device=device)

        q = torch.randn(total_q, num_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(total_k, num_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(total_k, num_heads, head_dim_v, device=device, dtype=dtype, requires_grad=True)

    else:
        q = torch.randn(batch_size, seqlen_q, num_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(batch_size, seqlen_k, num_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(batch_size, seqlen_k, num_heads, head_dim_v, device=device, dtype=dtype, requires_grad=True)

    try:
        # Run FA4 Fake Tensor Compilation
        if var_len:
            out_fa = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, max_seqlen_q=max(seqlens_q), max_seqlen_k=max(seqlens_k))
        else:
            out_fa = flash_attn_func(q, k, v)

        print("Success for Forward Pass Compilation.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Execution Failed: {e}")

if __name__ == "__main__":
    # Test Gemma 4 targets
    test_attention_correctness(batch_size=2, num_heads=4, seqlen_q=128, seqlen_k=128, head_dim=256)
    test_attention_correctness(batch_size=2, num_heads=4, seqlen_q=128, seqlen_k=128, head_dim=512)
    test_attention_correctness(batch_size=2, num_heads=4, seqlen_q=128, seqlen_k=128, head_dim=256, var_len=True)
    test_attention_correctness(batch_size=2, num_heads=4, seqlen_q=128, seqlen_k=128, head_dim=512, var_len=True)
    test_attention_correctness(batch_size=2, num_heads=4, seqlen_q=128, seqlen_k=128, head_dim=256, head_dim_v=512)
    test_attention_correctness(batch_size=2, num_heads=4, seqlen_q=128, seqlen_k=128, head_dim=256, head_dim_v=512, var_len=True)
