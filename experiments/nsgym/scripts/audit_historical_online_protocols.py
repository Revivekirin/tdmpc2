"""CPU-only historical versus completed online-2x2 protocol audit."""
import argparse
import json
import runpy
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/nsgym'))
    parser.add_argument('--output',type=Path,
                        default=Path('audits/research/phase0_d/study_report_final/online_2x2/historical_comparison'))
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    module=runpy.run_path(str(Path(__file__).resolve().parents[3]/
                            'tdmpc2/research/dynamics_shift/reporting/historical_online_audit.py'))
    result=module['audit_and_write'](args.root,args.output,verify_only=args.verify_only)
    print(json.dumps({k:result[k] for k in ('status','historical_rows','new_rows','gain_rows',
                                             'historical_q_new_a_parity')},indent=2))


if __name__=='__main__':main()
