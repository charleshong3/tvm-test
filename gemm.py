#!/usr/bin/env python3
"""
tune_gemm_l40s.py

Tuning a GEMM (M x K) * (K x N) -> (M x N) using TVM meta_schedule on NVIDIA L40S (sm_89).

Usage:
    python tune_gemm_l40s.py

Notes:
    - Make sure TVM is installed with CUDA support and your CUDA driver/toolkit supports sm_89.
    - Adjust M, N, K and num_trials to fit your time / hardware.
"""

import numpy as np
import tvm
from tvm import te
import torch

from tvm_benchmark_utils import (
    DEFAULT_TARGET,
    tune_tir_module,
    measure_tvm_performance,
    measure_pytorch_performance,
    calculate_gflops,
    print_benchmark_header,
    print_benchmark_results,
    print_comparison_summary,
    get_torch_dtype,
    check_correctness_generic,
    create_input_tensors,
)

# ----------------------------
# User parameters (tweak these)
# ----------------------------
M = 512   # rows of A and C
K = 512   # inner dimension
N = 512   # cols of B and C
dtype = "float32"

# How many measurement trials during autotune
NUM_TRIALS = 1000  # increase for better result (but takes longer)

LOG_FILE = "tvm_gemm_l40s.json"
TARGET = DEFAULT_TARGET

# ----------------------------
# Define workload (using IRModule approach for meta_schedule)
# ----------------------------
def create_matmul_mod(M, N, K, dtype):
    """Create a TVM IRModule for matrix multiplication."""
    A = te.placeholder((M, K), name="A", dtype=dtype)
    B = te.placeholder((K, N), name="B", dtype=dtype)
    k = te.reduce_axis((0, K), name="k")
    C = te.compute((M, N),
                   lambda i, j: te.sum(A[i, k] * B[k, j], axis=k),
                   name="C")
    
    # Create schedule and build IRModule
    func = te.create_prim_func([A, B, C])
    ir_module = tvm.IRModule({"main": func})
    return ir_module

def create_gemm_inputs(M, N, K, dtype, seed=None):
    """
    Create input tensors for GEMM (A, B, C).
    
    Args:
        M: Number of rows in A and C
        N: Number of columns in B and C
        K: Inner dimension (columns of A, rows of B)
        dtype: Data type string
        seed: Random seed (None for random, int for reproducible)
    
    Returns:
        Tuple of (a_np, b_np, c_np)
    """
    shapes = [(M, K), (K, N), (M, N)]
    ranges = [(-1, 1), (-1, 1), (0, 0)]  # (0, 0) creates zero tensor for output
    return create_input_tensors(shapes, dtype, seed=seed, ranges=ranges)

def tune_and_build(M, N, K, dtype, target, num_trials, log_file):
    """Tune and build GEMM module."""
    print("Creating meta_schedule task for matmul: M=%d, N=%d, K=%d, dtype=%s" % (M, N, K, dtype))
    mod = create_matmul_mod(M, N, K, dtype)
    print("IRModule created.")
    
    rt_mod = tune_tir_module(mod, target, num_trials, log_file)
    return rt_mod

def measure_module(rt_mod, M, N, K, dtype, target=None, dev=None):
    """Measure TVM module performance."""
    # Create random inputs
    a_np, b_np, c_np = create_gemm_inputs(M, N, K, dtype, seed=None)
    
    results = measure_tvm_performance(rt_mod, [a_np, b_np, c_np], dev)
    
    # Calculate GFLOPS
    total_ops = 2.0 * M * N * K
    gflops = calculate_gflops(total_ops, results['best_s'])
    results['gflops'] = float(gflops)
    
    print("Best time (ms): {:.6f}, Mean time (ms): {:.6f}, GFLOPS: {:.2f}".format(
        results['best_ms'], results['mean_ms'], results['gflops']))
    return results

def measure_pytorch_baseline(M, N, K, dtype, device="cuda:0"):
    """Measure PyTorch baseline GEMM performance."""
    print_benchmark_header("PyTorch Baseline Benchmark")
    
    torch_dtype = get_torch_dtype(dtype)
    
    # Create random tensors on GPU
    a_torch = torch.randn(M, K, dtype=torch_dtype, device=device)
    b_torch = torch.randn(K, N, dtype=torch_dtype, device=device)
    
    # Create a simple lambda for matmul
    model = lambda a, b: torch.matmul(a, b)
    
    results = measure_pytorch_performance(model, [a_torch, b_torch], device)
    
    # Calculate GFLOPS
    total_ops = 2.0 * M * N * K
    gflops = calculate_gflops(total_ops, results['best_s'])
    results['gflops'] = float(gflops)
    
    print("Best time (ms): {:.6f}, Mean time (ms): {:.6f}, GFLOPS: {:.2f}".format(
        results['best_ms'], results['mean_ms'], results['gflops']))
    return results

def check_correctness(rt_mod, M, N, K, dtype, device="cuda:0", rtol=1e-3, atol=1e-3):
    """Check correctness of TVM GEMM implementation against PyTorch."""
    # Create test data with fixed seed for reproducibility
    a_np, b_np, c_np = create_gemm_inputs(M, N, K, dtype, seed=42)
    
    # PyTorch model and inputs
    torch_dtype = get_torch_dtype(dtype)
    a_torch = torch.from_numpy(a_np).to(device).to(torch_dtype)
    b_torch = torch.from_numpy(b_np).to(device).to(torch_dtype)
    
    model = lambda a, b: torch.matmul(a, b)
    
    # Use generic correctness checker
    return check_correctness_generic(
        rt_mod=rt_mod,
        pytorch_model=model,
        tvm_inputs_np=[a_np, b_np, c_np],
        pytorch_inputs_torch=[a_torch, b_torch],
        output_index=-1,
        device=device,
        rtol=rtol,
        atol=atol,
        sample_slice=(0, slice(None, 5)),  # First row, first 5 elements
        dtype=dtype
    )

def main():
    # Step 1: Measure PyTorch baseline
    print_benchmark_header("Running PyTorch baseline for comparison...")
    pytorch_res = measure_pytorch_baseline(M, N, K, dtype)
    print_benchmark_results(pytorch_res, "PyTorch Baseline")

    # Step 2: Tune and build TVM module
    print_benchmark_header("Tuning and building TVM module...")
    rt_mod = tune_and_build(M, N, K, dtype, TARGET, NUM_TRIALS, LOG_FILE)
    
    # Step 3: Check correctness
    correctness_passed = check_correctness(rt_mod, M, N, K, dtype)
    
    if not correctness_passed:
        print("\n⚠ WARNING: Correctness check failed! Results may not be accurate.")
        print("Continuing with performance benchmarking anyway...\n")
    
    # Step 4: Measure TVM performance
    print_benchmark_header("Measuring TVM performance...")
    tvm_res = measure_module(rt_mod, M, N, K, dtype, TARGET)
    
    # Step 5: Print comparison summary
    params_str = f"M={M}, N={N}, K={K}, dtype={dtype}"
    print_comparison_summary("GEMM", params_str, pytorch_res, tvm_res)

if __name__ == "__main__":
    main()