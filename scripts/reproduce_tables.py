from __future__ import annotations
import os
import argparse
from src.utils.config import load_config
from src.eval.tables import generate_results_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs_dir', type=str, default=os.path.join('results', 'logs'))
    parser.add_argument('--config', type=str, default=os.path.join('configs', 'default.yaml'))
    args = parser.parse_args()

    cfg = load_config(args.config)
    table = generate_results_table(args.logs_dir, cfg)
    print(table)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
