"""Bounded CPU decoding ahead of training, without advancing checkpoint sampler state."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch


class InputPipeline:
    def __init__(self, scene, sampler, steps, workers=2, prefetch=4):
        self.scene = scene
        self.remaining = steps
        self.sampler = torch.Generator()
        self.sampler.set_state(sampler.get_state())
        self.executor = ThreadPoolExecutor(max_workers=workers) if workers else None
        self.pending = deque()
        if self.executor:
            for _ in range(min(steps, prefetch)):
                self._submit()

    def _submit(self):
        index = self.scene.train_ids[
            torch.randint(len(self.scene.train_ids), (), generator=self.sampler).item()
        ]
        self.pending.append((index, self.executor.submit(self.scene.load, index, "cpu", True)))
        self.remaining -= 1

    def load(self, index, device):
        if self.executor is None:
            sample = self.scene.load(index, device)
            return sample
        expected, future = self.pending.popleft()
        if expected != index:
            raise RuntimeError("Input prefetch order differs from training sampler")
        sample = future.result()
        if self.remaining:
            self._submit()
        sample = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample.items()}
        sample["pixels"] = sample["pixels"].float().div_(255)
        return sample

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
