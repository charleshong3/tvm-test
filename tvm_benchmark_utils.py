#!/usr/bin/env python3
"""
tvm_benchmark_utils.py

Common utilities for TVM benchmarking on NVIDIA L40S (sm_89).
"""

import os
import time
import numpy as np
import tvm
from tvm import meta_schedule as ms
import tvm.runtime
import torch

# Default target for L40S
DEFAULT_TARGET = tvm.target.Target("nvidia/nvidia-l40s")

def setup_database(log_file, clean=True):
    """
    Setup TVM meta_schedule database.
    
    Args:
        log_file: Path to the tuning log file
        clean: If True, remove existing log files
    
    Returns:
        JSONDatabase instance
    """
    workload_file = log_file.replace(".json", "_workload.json")
    
    if clean:
        if os.path.exists(log_file):
            print(f"Removing existing log: {log_file}")
            os.remove(log_file)
        if os.path.exists(workload_file):
            print(f"Removing existing workload file: {workload_file}")
            os.remove(workload_file)
    
    database = ms.database.JSONDatabase(
        path_workload=workload_file,
        path_tuning_record=log_file,
        module_equality="structural"
    )
    
    return database

def tune_tir_module(mod, target, num_trials, log_file, work_dir="./tune_tmp"):
    """
    Tune a TIR module using meta_schedule.
    
    Args:
        mod: TVM IRModule to tune
        target: TVM target
        num_trials: Number of tuning trials
        log_file: Path to save tuning results
        work_dir: Working directory for tuning
    
    Returns:
        Compiled runtime module
    """
    database = setup_database(log_file, clean=True)
    
    print(f"Starting tuning for {num_trials} trials...")
    start = time.time()
    
    try:
        database = ms.tune_tir(
            mod=mod,
            target=target,
            work_dir=work_dir,
            max_trials_global=num_trials,
            num_trials_per_iter=min(100, num_trials),
            runner=ms.runner.LocalRunner(timeout_sec=60),
            database=database,
        )
    except Exception as e:
        print(f"Error during tuning: {e}")
        raise
    
    elapsed = time.time() - start
    print(f"Tuning finished in {elapsed:.2f} sec")
    print(f"Tuning log written to: {log_file}")
    
    # Compile the module with the best schedule
    print("Compiling module with best schedule...")
    with target:
        with database:
            sch = ms.tir_integration.compile_tir(database, mod, target=target)
    rt_mod = tvm.build(sch.mod, target=target)
    
    return rt_mod

def time_execution_with_cuda_event(
    kernel_fn: callable,
    *args,
    num_warmup: int = 3,
    num_trials: int = 10,
    verbose: bool = False,
    device: torch.device = None,
) -> list[float]:
    """
    Time a CUDA kernel function over multiple trials using torch.cuda.Event

    Args:
        kernel_fn: Function to time
        *args: Arguments to pass to kernel_fn
        num_trials: Number of timing trials to run
        verbose: Whether to print per-trial timing info
        device: CUDA device to use, if None, use current device

    Returns:
        List of elapsed times in milliseconds
    """
    if device is None:
        if verbose:
            print(f"Using current device: {torch.cuda.current_device()}")
        device = torch.cuda.current_device()

    # Warm ups
    for _ in range(num_warmup):
        kernel_fn(*args)
        torch.cuda.synchronize(device=device)

    print(
        f"[Profiling] Using device: {device} {torch.cuda.get_device_name(device)}, warm up {num_warmup}, trials {num_trials}"
    )
    elapsed_times = []

    # Actual trials
    for trial in range(num_trials):
        # create event marker default is not interprocess
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        kernel_fn(*args)
        end_event.record()

        # Synchronize to ensure the events have completed
        torch.cuda.synchronize(device=device)

        # Calculate the elapsed time in milliseconds
        elapsed_time_ms = start_event.elapsed_time(end_event)
        if verbose:
            print(f"Trial {trial + 1}: {elapsed_time_ms:.3g} ms")
        elapsed_times.append(elapsed_time_ms)

    return elapsed_times

def measure_tvm_performance(rt_mod, args_np, dev=None, number=100):
    """
    Measure performance of a TVM module.
    
    Args:
        rt_mod: Compiled TVM runtime module
        args_np: List of numpy arrays as inputs/outputs
        dev: TVM device (defaults to cuda:0)
        number: Number of runs for timing
    
    Returns:
        Dictionary with best_ms, mean_ms, and times array
    """
    if dev is None:
        dev = tvm.cuda(0)
    
    # Convert numpy arrays to TVM tensors
    args_tvm = [tvm.runtime.tensor(arg, dev) for arg in args_np]
    
    # # Time evaluator
    # ftimer = rt_mod.time_evaluator("main", dev, number=number)
    # prof_res = ftimer(*args_tvm)
    # times = np.array(prof_res.results)  # seconds

    # Run TVM module
    # rt_mod["main"](*tvm_tensors)
    times = time_execution_with_cuda_event(rt_mod["main"], *args_tvm, num_trials=number)
    times = np.array(times)
    best_ms = times.min()
    mean_ms = times.mean()
    best_s = best_ms / 1000
    mean_s = mean_ms / 1000
    
    return {
        "best_ms": float(best_ms),
        "mean_ms": float(mean_ms),
        "best_s": float(best_s),
        "mean_s": float(mean_s),
        "times": times
    }


def measure_pytorch_performance(model, input_tensors, device="cuda:0", n_warmup=3, n_run=100):
    """
    Measure PyTorch baseline performance.
    
    Args:
        model: PyTorch model (should be in eval mode)
        input_tensors: List of input tensors (already on GPU)
        device: Device string
        n_warmup: Number of warmup iterations
        n_run: Number of benchmark runs
    
    Returns:
        Dictionary with best_ms, mean_ms, and times array
    """
    # # Warmup
    # with torch.no_grad():
    #     for _ in range(n_warmup):
    #         if isinstance(input_tensors, (list, tuple)):
    #             output = model(*input_tensors)
    #         else:
    #             output = model(input_tensors)
    #         torch.cuda.synchronize()
    # 
    # # Benchmark
    # times = []
    # with torch.no_grad():
    #     for _ in range(n_run):
    #         torch.cuda.synchronize()
    #         start = time.time()
    #         if isinstance(input_tensors, (list, tuple)):
    #             output = model(*input_tensors)
    #         else:
    #             output = model(input_tensors)
    #         torch.cuda.synchronize()
    #         end = time.time()
    #         times.append(end - start)

    # Use time_execution_with_cuda_event for more accurate timings
    if isinstance(input_tensors, (list, tuple)):
        args = input_tensors
    else:
        args = [input_tensors]
    times = time_execution_with_cuda_event(model, *args, num_trials=n_run)

    times = np.array(times)
    best_ms = times.min()
    mean_ms = times.mean()
    best_s = best_ms / 1000
    mean_s = mean_ms / 1000

    return {
        "best_ms": float(best_ms),
        "mean_ms": float(mean_ms),
        "best_s": float(best_s),
        "mean_s": float(mean_s),
        "times": times
    }

def calculate_gflops(total_ops, time_seconds):
    """Calculate GFLOPS from total operations and time in seconds."""
    return total_ops / (time_seconds * 1e9)

def print_benchmark_header(title):
    """Print a formatted benchmark header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def print_benchmark_results(results, label="Results"):
    """
    Print benchmark results.
    
    Args:
        results: Dictionary with best_ms, mean_ms, and optionally gflops
        label: Label for the results
    """
    print(f"\n{label}:")
    print(f"  Best time: {results['best_ms']:.6f} ms")
    print(f"  Mean time: {results['mean_ms']:.6f} ms")
    if 'gflops' in results:
        print(f"  GFLOPS:    {results['gflops']:.2f}")

def print_comparison_summary(name, params_str, pytorch_res, tvm_res):
    """
    Print a comparison summary between PyTorch and TVM.
    
    Args:
        name: Name of the operation
        params_str: String describing parameters
        pytorch_res: PyTorch results dictionary
        tvm_res: TVM results dictionary
    """
    print_benchmark_header("PERFORMANCE COMPARISON SUMMARY")
    print(f"{name} parameters: {params_str}")
    
    print_benchmark_results(pytorch_res, "PyTorch Baseline")
    print_benchmark_results(tvm_res, "TVM Tuned")
    
    speedup = pytorch_res['best_ms'] / tvm_res['best_ms']
    print(f"\nSpeedup: {speedup:.2f}x")
    
    if 'gflops' in pytorch_res and 'gflops' in tvm_res:
        gflops_improvement = (tvm_res['gflops'] / pytorch_res['gflops'] - 1) * 100
        print(f"GFLOPS improvement: {gflops_improvement:.2f}%")
    
    print("=" * 60)

def get_torch_dtype(dtype_str):
    """Convert dtype string to torch dtype."""
    if dtype_str == "float32":
        return torch.float32
    elif dtype_str == "float16":
        return torch.float16
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")

def create_random_tensor(shape, dtype, low=-1.0, high=1.0, seed=None):
    """
    Create a random numpy array with uniform distribution.
    
    Args:
        shape: Tuple specifying the shape
        dtype: Data type string
        low: Lower bound of uniform distribution
        high: Upper bound of uniform distribution
        seed: Random seed (if None, uses current state)
    
    Returns:
        numpy array
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.uniform(low, high, size=shape).astype(dtype)

def create_zero_tensor(shape, dtype):
    """
    Create a zero-filled numpy array.
    
    Args:
        shape: Tuple specifying the shape
        dtype: Data type string
    
    Returns:
        numpy array
    """
    return np.zeros(shape, dtype=dtype)

def create_input_tensors(shapes, dtype, seed=42, ranges=None):
    """
    Create multiple random input tensors with optional output buffer.
    
    Args:
        shapes: List of tuples specifying shapes
        dtype: Data type string
        seed: Random seed for reproducibility
        ranges: Optional list of (low, high) tuples for each tensor
                If None, uses (-1, 1) for all. Use (0, 0) for zero tensor.
    
    Returns:
        List of numpy arrays
    """
    if seed is not None:
        np.random.seed(seed)
    
    if ranges is None:
        ranges = [(-1.0, 1.0)] * len(shapes)
    
    tensors = []
    for shape, (low, high) in zip(shapes, ranges):
        if low == 0 and high == 0:
            # Create zero tensor (for output buffers)
            tensors.append(create_zero_tensor(shape, dtype))
        else:
            tensors.append(np.random.uniform(low, high, size=shape).astype(dtype))
    
    return tensors

def check_correctness_generic(rt_mod, pytorch_model, tvm_inputs_np, pytorch_inputs_torch, 
                              output_index=-1, device="cuda:0", rtol=1e-3, atol=1e-3, 
                              sample_slice=None, dtype="float32"):
    """
    Generic correctness checking between TVM and PyTorch implementations.
    
    Args:
        rt_mod: TVM runtime module
        pytorch_model: PyTorch model (should be in eval mode)
        tvm_inputs_np: List of numpy arrays as inputs for TVM (includes output buffer)
        pytorch_inputs_torch: PyTorch tensors or list of tensors as inputs
        output_index: Index of output in tvm_inputs_np (-1 means last element)
        device: Device string for PyTorch
        rtol: Relative tolerance for np.allclose
        atol: Absolute tolerance for np.allclose
        sample_slice: Optional tuple for slicing to show sample values (e.g., (0, 0, 0, slice(None, 5)))
        dtype: Data type string
    
    Returns:
        bool: True if outputs match within tolerance, False otherwise
    """
    print("\n" + "="*60)
    print("CORRECTNESS CHECK: TVM vs PyTorch")
    print("="*60)
    
    # --- PyTorch inference ---
    print("Running PyTorch inference...")
    torch_dtype = get_torch_dtype(dtype)
    
    with torch.no_grad():
        if isinstance(pytorch_inputs_torch, (list, tuple)):
            output_torch = pytorch_model(*pytorch_inputs_torch)
        else:
            output_torch = pytorch_model(pytorch_inputs_torch)
    
    output_torch_np = output_torch.cpu().numpy().astype(dtype)
    
    # --- TVM inference ---
    print("Running TVM inference with tuned module...")
    
    # Convert numpy arrays to TVM tensors
    dev = tvm.cuda(0)
    tvm_tensors = [tvm.runtime.tensor(arr, dev) for arr in tvm_inputs_np]
    
    # Run TVM module
    rt_mod["main"](*tvm_tensors)
    
    # Get output
    output_tvm_np = tvm_tensors[output_index].numpy()
    
    # --- Compare outputs ---
    print("\nComparing outputs...")
    print(f"PyTorch output shape: {output_torch_np.shape}")
    print(f"TVM output shape: {output_tvm_np.shape}")
    print(f"PyTorch output range: [{output_torch_np.min():.6f}, {output_torch_np.max():.6f}]")
    print(f"TVM output range: [{output_tvm_np.min():.6f}, {output_tvm_np.max():.6f}]")
    
    # Calculate differences
    abs_diff = np.abs(output_torch_np - output_tvm_np)
    rel_diff = abs_diff / (np.abs(output_torch_np) + 1e-8)
    
    max_abs_diff = abs_diff.max()
    max_rel_diff = rel_diff.max()
    mean_abs_diff = abs_diff.mean()
    mean_rel_diff = rel_diff.mean()
    
    print(f"\nDifference statistics:")
    print(f"  Max absolute diff: {max_abs_diff:.6e}")
    print(f"  Mean absolute diff: {mean_abs_diff:.6e}")
    print(f"  Max relative diff: {max_rel_diff:.6e}")
    print(f"  Mean relative diff: {mean_rel_diff:.6e}")
    
    # Check if outputs match within tolerance
    outputs_match = np.allclose(output_torch_np, output_tvm_np, rtol=rtol, atol=atol)
    
    if outputs_match:
        print(f"\n✓ PASSED: Outputs match within tolerance (rtol={rtol}, atol={atol})")
    else:
        print(f"\n✗ FAILED: Outputs do NOT match within tolerance (rtol={rtol}, atol={atol})")
    
    # Show sample values
    if sample_slice is not None:
        print("\nSample values:")
        try:
            pytorch_sample = output_torch_np[sample_slice]
            tvm_sample = output_tvm_np[sample_slice]
            diff_sample = abs_diff[sample_slice]
            print(f"  PyTorch: {pytorch_sample}")
            print(f"  TVM:     {tvm_sample}")
            print(f"  Diff:    {diff_sample}")
        except:
            # If slicing fails, show flattened samples
            print(f"  PyTorch: {output_torch_np.flatten()[:5]}")
            print(f"  TVM:     {output_tvm_np.flatten()[:5]}")
            print(f"  Diff:    {abs_diff.flatten()[:5]}")
    
    print("="*60)
    return outputs_match

