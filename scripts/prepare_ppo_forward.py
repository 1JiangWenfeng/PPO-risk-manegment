"""Run each annual supervision stage in an independent foreground process."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.multiasset_ppo.forward import A500_COLUMNS, prepare, train_model, predict_model, assemble, audit_source

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','audit-source','train','predict','assemble'])
    parser.add_argument('--out',required=True)
    parser.add_argument('--source')
    parser.add_argument('--bundle')
    parser.add_argument('--year',type=int)
    parser.add_argument('--model',choices=['LightGBM','XGBoost','MLP'])
    parser.add_argument('--years',nargs='+')
    parser.add_argument('--exclude-a500', action='store_true')
    a=parser.parse_args()
    if a.phase=='prepare': prepare(a.source,a.bundle,a.out,a.year,
                                  excluded_features=A500_COLUMNS if a.exclude_a500 else ())
    elif a.phase=='audit-source': audit_source(a.out)
    elif a.phase=='train': train_model(a.out,a.model)
    elif a.phase=='predict': predict_model(a.out,a.model)
    else: assemble(a.years,a.out)

if __name__=='__main__': main()
