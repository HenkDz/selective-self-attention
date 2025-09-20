#!/usr/bin/env python3
"""
Simple test of SSA components
"""

import torch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from src.models.modules import SelectiveSelfAttention
    print("✅ Successfully imported SelectiveSelfAttention")

    # Create a small SSA attention layer
    ssa = SelectiveSelfAttention(dim=64, num_heads=8)
    print("✅ Successfully created SSA layer")

    # Test with dummy input
    x = torch.randn(2, 10, 64)
    output = ssa(x)
    print(f"✅ SSA forward pass successful, output shape: {output.shape}")

    # Test spikiness
    spikiness = ssa.get_attention_spikiness(x)
    print(f"✅ Spikiness calculation successful: {spikiness:.4f}")

    print("🎉 All tests passed!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
