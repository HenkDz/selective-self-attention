from __future__ import annotations
import os
import argparse

from src.utils.config import load_config
from src.models import create_backbone, create_head
from src.algorithms import CoreAlgorithm

try:
    import torch
except Exception:
    torch = None  # type: ignore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    args = parser.parse_args()

    cfg = load_config(args.config)
    backbone = create_backbone(cfg)
    head = create_head({'head': {'in_dim': cfg.get('model', {}).get('hidden_dims', [32, 32])[-1], 'out_dim': cfg.get('head', {}).get('out_dim', 10)}})

    if torch is not None:
        import torch.nn as nn
        model = nn.Sequential(backbone, head)
        algo = CoreAlgorithm(model=model, losses=None, optimizer=None, schedulers=None, config=cfg)
        x = torch.randn(2, int(cfg.get('model', {}).get('input_dim', 16)))
        y = algo.inference(x)
        print('Pred shape:', tuple(y.shape) if hasattr(y, 'shape') else type(y))
    else:
        print('Torch not available; cannot run prediction demo.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
