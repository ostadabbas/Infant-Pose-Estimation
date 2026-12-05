"""CPU / GPU selection for the tools scripts (config key DEVICE: auto | cuda | cpu).

auto uses the GPU when torch can see one and falls back to the CPU otherwise.
Override from the command line with `DEVICE cpu` (or `DEVICE cuda` to fail fast
when no GPU is visible).
"""
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class SingleDevice(nn.Module):
    """CPU stand-in for DataParallel: same .module attribute and 'module.' state_dict
    keys, so checkpoints are interchangeable between CPU and GPU runs."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def get_device(cfg):
    want = cfg.DEVICE.lower()
    if want not in ('auto', 'cuda', 'cpu'):
        raise ValueError("DEVICE must be auto, cuda or cpu, got {!r}".format(cfg.DEVICE))
    # is_available() alone can be True with 0 visible devices (e.g. CUDA_VISIBLE_DEVICES="")
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if want == 'cuda' and not has_cuda:
        raise RuntimeError('DEVICE cuda requested, but torch sees no GPU '
                           '(CPU-only torch build or no NVIDIA driver). Use DEVICE cpu.')
    if want == 'auto':
        want = 'cuda' if has_cuda else 'cpu'
    device = torch.device(want)
    if device.type == 'cuda':
        bad = [g for g in cfg.GPUS if g >= torch.cuda.device_count()]
        if bad:
            raise RuntimeError('GPUS {} not visible: torch sees {} GPU(s). Fix GPUS or use DEVICE cpu.'
                               .format(bad, torch.cuda.device_count()))
        logger.info('=> device: cuda, GPUs {} ({})'.format(
            list(cfg.GPUS), torch.cuda.get_device_name(cfg.GPUS[0])))
    else:
        logger.info('=> device: cpu ({} threads). Fine for testing; training is very slow.'
                    .format(torch.get_num_threads()))
    return device


def wrap_model(model, cfg, device):
    if device.type == 'cuda':
        return nn.DataParallel(model, device_ids=cfg.GPUS).cuda()
    return SingleDevice(model)


def pin_memory(cfg, device):
    return cfg.PIN_MEMORY and device.type == 'cuda'
