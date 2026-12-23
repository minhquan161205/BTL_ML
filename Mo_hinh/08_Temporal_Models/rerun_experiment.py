"""Replay a fixed experiment into a fresh directory without editing snapshots."""
import argparse
from pathlib import Path
from importlib import import_module
import torch
from threadpoolctl import threadpool_limits

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--round',choices=['initial','revision','normalization'],required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--threads',type=int,default=4)
 a=p.parse_args();root=Path(__file__).resolve().parents[2];out=a.output.resolve()
 if not out.is_relative_to(root):p.error('Output must be inside this repository')
 if out.exists():p.error('Output already exists; choose a new directory')
 if a.threads<1:p.error('Threads must be positive')
 runner=import_module({'initial':'run_temporal','revision':'run_revision','normalization':'run_normalization'}[a.round])
 runner.OUT=out;torch.set_num_threads(a.threads)
 with threadpool_limits(limits=a.threads):runner.main()

if __name__=='__main__':main()
