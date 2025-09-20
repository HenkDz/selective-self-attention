from __future__ import annotations
import os
import argparse
from src.utils.config import load_config
from src.eval.figures import plot_training_curves, save_figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs_dir', type=str, default=os.path.join('results', 'logs'))
    parser.add_argument('--out', type=str, default=os.path.join('results', 'artifacts', 'training_curves.png'))
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    args = parser.parse_args()

    cfg = load_config(args.config)
    fig = plot_training_curves(args.logs_dir, cfg)
    save_figure(fig, args.out)
    print(f'Figure saved to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
