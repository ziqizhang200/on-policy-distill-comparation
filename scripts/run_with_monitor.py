"""Start a read-only monitor and run a training module in the foreground.

Example: python -m scripts.run_with_monitor --run D:/runs/a -- scripts.run_sft_baseline --config config.json --output D:/runs/a
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,action='append',required=True,help='Output directory to monitor; may repeat')
    parser.add_argument('--experiments-root',type=Path,help='Optional directory of experiment runs')
    parser.add_argument('--manager-status',type=Path,help='Manager status JSON for following the active run')
    parser.add_argument('training',nargs=argparse.REMAINDER,help='-- followed by Python module and its existing arguments')
    args=parser.parse_args(argv)
    training=args.training
    if training and training[0]=='--': training=training[1:]
    if not training or not training[0] or training[0].startswith('-'):
        parser.error('Provide -- followed by a training module and its arguments')
    executable=Path(sys.executable)
    candidate=executable.with_name('pythonw.exe')
    gui_python=str(candidate if os.name=='nt' and candidate.is_file() else executable)
    command=[gui_python,'-m','scripts.monitor_training']
    for path in args.run: command.extend(['--run',str(path)])
    if args.experiments_root: command.extend(['--experiments-root',str(args.experiments_root)])
    if args.manager_status: command.extend(['--manager-status',str(args.manager_status)])
    # A separate process keeps the read-only window open after training exits.
    subprocess.Popen(command,close_fds=True)
    return subprocess.run([sys.executable,'-m',*training],check=False).returncode

if __name__=='__main__': raise SystemExit(main())
