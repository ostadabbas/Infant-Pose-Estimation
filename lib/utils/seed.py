"""Seeding and deterministic setup for the training scripts (--seed N)."""
import os
import random

import numpy as np
import torch


def seed_everything(seed):
    """Seed Python, NumPy and torch (CPU + all GPUs) and force deterministic kernels.

    Call before the first CUDA operation: CUBLAS_WORKSPACE_CONFIG only takes effect if
    it is set before cuBLAS is initialised. This overrides the CUDNN.BENCHMARK and
    CUDNN.DETERMINISTIC config values. With use_deterministic_algorithms(True), torch
    raises an error on any op that has no deterministic implementation, so a
    successful seeded run is reproducible on the same hardware and software stack.
    """
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    # torch already seeds each worker from the loader's generator; derive the
    # NumPy and Python seeds from it so data augmentation is reproducible too.
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loader_kwargs(seed):
    """Extra DataLoader kwargs for reproducible shuffling/augmentation ({} if seed is None)."""
    if seed is None:
        return {}
    generator = torch.Generator()
    generator.manual_seed(seed)
    return dict(worker_init_fn=seed_worker, generator=generator)
