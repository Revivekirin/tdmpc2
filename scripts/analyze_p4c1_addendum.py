#!/usr/bin/env python3
"""Analyze saved P4C-1 results without new model or simulator work."""

import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tdmpc2"))
from research.dynamics_shift.p4c1_addendum import run  # noqa: E402


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrated-root",type=Path,required=True)
    parser.add_argument("--propagation-steps",type=Path,required=True)
    parser.add_argument("--p3-root",type=Path,action="append",required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.integrated_root,args.propagation_steps,args.p3_root,args.output_dir)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
