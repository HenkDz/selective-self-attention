from __future__ import annotations
import os
import argparse
from copy import deepcopy

from src.utils.config import load_config, save_config


def run_ablation(cfg, overrides, out_dir):
    # This is a lightweight placeholder; in practice call the training entry with overrides.
    cfg2 = deepcopy(cfg)
    # apply overrides
    for k, v in overrides.items():
        sect, key = k.split('.', 1) if '.' in k else (None, k)
        if sect and sect in cfg2 and isinstance(cfg2[sect], dict):
            cfg2[sect][key] = v
        else:
            cfg2[key] = v
    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg2, os.path.join(out_dir, 'config_used.yaml'))
    print(f'[ablation] would run with overrides={overrides} -> saved at {out_dir}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    parser.add_argument('--out_dir', type=str, default=os.path.join('results', 'ablations'))
    args = parser.parse_args()

    base = load_config(args.config)
    ablations = [
        {'optimizer.lr': 1e-2},
        {'optimizer.lr': 1e-4},
        {'model.input_dim': 8},
    ]
    for i, overrides in enumerate(ablations, 1):
        run_ablation(base, overrides, os.path.join(args.out_dir, f'ablation_{i}'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
