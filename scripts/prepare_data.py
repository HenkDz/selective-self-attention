from __future__ import annotations
import argparse
from src.data.download_prepare import prepare


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--dataset', type=str, default='dataset1', help='Dataset to prepare')
  parser.add_argument('--root', type=str, default='data', help='Root directory for data')
  args = parser.parse_args()
  prepare(args.dataset, args.root)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
