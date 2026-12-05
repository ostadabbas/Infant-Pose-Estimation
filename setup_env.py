#!/usr/bin/env python
"""Create (or update) the FiDIP conda env with the right PyTorch build.

    python setup_env.py              # detect: GPU build if an NVIDIA driver is usable, else CPU
    python setup_env.py --cpu        # force the CPU build
    python setup_env.py --gpu        # force the GPU build (CUDA 12.1 wheels)
    python setup_env.py --dry-run    # only show what would run

Run it with any Python 3 (e.g. conda's base env); it uses only the standard library.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GPU_YML = os.path.join(HERE, 'environment.yml')
CPU_YML = os.path.join(HERE, 'environment-cpu.yml')


def detect_gpu():
    """(use_gpu, reason). The cu121 wheels need an NVIDIA driver that supports CUDA 12.x."""
    if platform.system() == 'Darwin':
        return False, 'macOS: no CUDA builds of PyTorch'
    smi = shutil.which('nvidia-smi')
    if not smi:
        return False, 'nvidia-smi not found (no NVIDIA driver)'
    try:
        gpus = subprocess.run([smi, '-L'], capture_output=True, text=True, timeout=30).stdout
        out = subprocess.run([smi], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return False, 'nvidia-smi failed: {}'.format(e)
    names = re.findall(r'^GPU \d+: ([^(]+)', gpus, re.M)
    if not names:
        return False, 'nvidia-smi found no GPU'
    # "CUDA Version: 12.4" (older drivers) or "CUDA UMD Version: 13.3" (newer ones)
    m = re.search(r'CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)', out)
    if not m:
        return True, '{} (driver CUDA version not shown; assuming 12.x or newer)'.format(names[0].strip())
    cuda = (int(m.group(1)), int(m.group(2)))
    if cuda < (12, 0):
        return False, 'driver supports CUDA {}.{} only; the GPU build needs 12.x (update the driver)'.format(*cuda)
    return True, '{}, driver supports CUDA {}.{}'.format(names[0].strip(), *cuda)


def find_conda():
    exe = os.environ.get('CONDA_EXE') or shutil.which('mamba') or shutil.which('conda')
    if not exe:
        sys.exit('conda not found. Install Miniconda/Miniforge, or run this from a conda prompt.')
    return exe


def env_exists(conda, name):
    out = subprocess.run([conda, 'env', 'list', '--json'], capture_output=True, text=True).stdout
    return any(os.path.basename(p) == name for p in json.loads(out or '{"envs": []}')['envs'])


def run(cmd, dry):
    print('$ ' + ' '.join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    force = ap.add_mutually_exclusive_group()
    force.add_argument('--cpu', action='store_true', help='force the CPU build')
    force.add_argument('--gpu', action='store_true', help='force the GPU build')
    ap.add_argument('-n', '--name', default='fidip', help='env name (default: fidip)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    if args.cpu or args.gpu:
        use_gpu, reason = args.gpu, 'forced by --{}'.format('gpu' if args.gpu else 'cpu')
    else:
        use_gpu, reason = detect_gpu()
    yml = GPU_YML if use_gpu else CPU_YML
    print('=> {} build ({}) -> {}'.format('GPU' if use_gpu else 'CPU', reason, os.path.basename(yml)))

    conda = find_conda()
    verb = 'update' if env_exists(conda, args.name) else 'create'
    cmd = [conda, 'env', verb, '-n', args.name, '-f', yml]
    if verb == 'update':
        cmd.append('--prune')
    run(cmd, args.dry_run)

    check = ('import torch; print("torch", torch.__version__, "| GPU visible:", torch.cuda.is_available())')
    run([conda, 'run', '-n', args.name, 'python', '-c', check], args.dry_run)
    run([conda, 'run', '-n', args.name, 'hf', 'version'], args.dry_run)
    print('\nDone. conda activate {}'.format(args.name))
    if not use_gpu:
        print('CPU build: testing works as in the README; training is very slow.')


if __name__ == '__main__':
    main()
