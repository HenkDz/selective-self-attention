from __future__ import annotations
import os
import argparse
from itertools import product
from copy import deepcopy

from src.utils.config import load_config, save_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    parser.add_argument('--out_dir', type=str, default=os.path.join('results', 'sweeps'))
    args = parser.parse_args()

    base = load_config(args.config)
    lr_list = [1e-3, 3e-4]
    bs_list = [8, 32]
    combos = list(product(lr_list, bs_list))
    for i, (lr, bs) in enumerate(combos, 1):
        cfg2 = deepcopy(base)
        cfg2['optimizer']['lr'] = lr
        cfg2['training']['batch_size'] = bs
        out = os.path.join(args.out_dir, f'lr{lr}_bs{bs}')
        os.makedirs(out, exist_ok=True)
        save_config(cfg2, os.path.join(out, 'config_used.yaml'))
        print(f'[sweep] would run lr={lr}, bs={bs} -> saved at {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
