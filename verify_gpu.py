#!/usr/bin/env python3
"""Quick GPU verification script"""

import torch
from pathlib import Path

print("=" * 60)
print("GPU VERIFICATION")
print("=" * 60)

# Check CUDA
print(f"✓ CUDA available: {torch.cuda.is_available()}")
print(f"✓ CUDA device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"✓ Current device: {torch.cuda.current_device()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")

# Test tensor creation on GPU
print("\nTesting tensor operations on GPU:")
if torch.cuda.is_available():
    x = torch.randn(1000, 1000, device='cuda:0')
    y = torch.randn(1000, 1000, device='cuda:0')
    z = torch.matmul(x, y)
    print(f"✓ Tensor created on cuda:0")
    print(f"  Tensor device: {z.device}")
    print(f"  Computation successful")
else:
    print("✗ CUDA not available!")

print("=" * 60)
