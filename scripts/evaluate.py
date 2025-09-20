from __future__ import annotations
import os
import argparse

from src.utils.config import load_config
from src.utils.logging import get_logger
from src.models import create_backbone, create_head
from src.losses import CompositeLoss
from src.algorithms import CoreAlgorithm

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except Exception:
    torch = None  # type: ignore


def build_dummy_loader(cfg):
    if torch is None:
        return None
    bs = int(cfg.get('training', {}).get('batch_size', 8))
    input_dim = int(cfg.get('model', {}).get('input_dim', 16))
    out_dim = int(cfg.get('head', {}).get('out_dim', 10))
    N = int(cfg.get('data', {}).get('num_samples', 64))
    x = torch.randn(N, input_dim)
    y = torch.randint(0, out_dim, (N,))
    ds = TensorDataset(x, y)
    def _collate(batch):
        xb, yb = zip(*batch)
        return {'inputs': torch.stack(xb), 'targets': torch.stack(yb)}
    return DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=_collate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger('evaluate')

    backbone = create_backbone(cfg)
    head = create_head({'head': {'in_dim': cfg.get('model', {}).get('hidden_dims', [32, 32])[-1], 'out_dim': cfg.get('head', {}).get('out_dim', 10)}})
    if torch is not None:
        import torch.nn as nn
        model = nn.Sequential(backbone, head)
    else:
        logger.warning('Torch not available; exiting.')
        return 0

    loss_fn = CompositeLoss(model=model, config=cfg.get('loss', {}))
    algo = CoreAlgorithm(model=model, losses=loss_fn, optimizer=None, schedulers=None, config=cfg)
    val_loader = build_dummy_loader(cfg)
    if val_loader is None:
        logger.warning('Torch not available; skipping evaluation.')
        return 0

    # Simple evaluation: run inference over validation loader
    n = 0
    for batch in val_loader:
        _ = algo.inference(batch['inputs'])
        n += 1
        if n >= 5:  # limit runtime
            break
    logger.info('Evaluation ran for %d batches', n)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
