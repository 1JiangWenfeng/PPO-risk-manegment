"""Explicit development-only ETF research backtest; does not fit models."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.research_etf_backtest import run

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--config',default='configs/etf-research-backtest.json')
    args=parser.parse_args()
    run(ROOT,ROOT/args.config,ROOT/args.output)
