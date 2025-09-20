from __future__ import annotations
import os
import argparse

from src.utils.config import load_config
from src.utils.logging import get_logger
from src.models import create_backbone, create_head
from src.losses import CompositeLoss
from src.algorithms import CoreAlgorithm
from src.algorithms.optimization import build_optimizer, build_scheduler

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except Exception:
    torch = None  # type: ignore


def build_dummy_loaders(cfg):
    if torch is None:
        return [], []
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
    train_loader = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=_collate)
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger('train')

    backbone = create_backbone(cfg)
    head = create_head({'head': {'in_dim': cfg.get('model', {}).get('hidden_dims', [32, 32])[-1], 'out_dim': cfg.get('head', {}).get('out_dim', 10)}})

    # Build a simple sequential model if torch available
    if torch is not None:
        import torch.nn as nn
        model = nn.Sequential(backbone, head)
    else:
        model = backbone  # placeholder

    loss_fn = CompositeLoss(model=model, config=cfg.get('loss', {}))

    optimizer = None
    scheduler = None
    if torch is not None and hasattr(model, 'parameters'):
        optimizer = build_optimizer(model.parameters(), {'optimizer': cfg.get('optimizer', {})})
        scheduler = build_scheduler(optimizer, {'scheduler': cfg.get('scheduler', {})})

    algo = CoreAlgorithm(model=model, losses=loss_fn, optimizer=optimizer, schedulers=scheduler, config=cfg)

    train_loader, val_loader = build_dummy_loaders(cfg)
    if not train_loader:
        logger.warning('Torch not available; skipping training loop.')
        return 0

    from src.trainers import Trainer
    trainer = Trainer(algo, train_loader, val_loader, cfg)
    trainer.fit()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
