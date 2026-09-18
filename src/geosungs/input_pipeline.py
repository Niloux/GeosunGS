"""Bounded CPU decode and CUDA upload queues, preserving the checkpoint sampler."""

import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch

from .progress import logger


@dataclass
class _Slot:
    host: dict = field(default_factory=dict)
    gpu: dict = field(default_factory=dict)
    upload_pixels: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None
    consumed: torch.cuda.Event | None = None
    sample: dict | None = None
    index: int = -1


class InputPipeline:
    def __init__(
        self,
        scene,
        sampler,
        steps,
        workers=2,
        prefetch=4,
        device="cuda:0",
        gpu_prefetch=2,
    ):
        self.scene = scene
        self.remaining = steps
        self.steps = steps
        self.prefetch = prefetch
        self.device = torch.device(device)
        self.sampler = torch.Generator()
        self.sampler.set_state(sampler.get_state())
        self.executor = ThreadPoolExecutor(max_workers=workers) if workers else None
        self.pending = deque()
        self.async_upload = bool(workers and self.device.type == "cuda")
        self.ready = queue.Queue(maxsize=gpu_prefetch)
        # Ready images plus the image currently used by training. No dataset-sized cache.
        self.free = queue.Queue(maxsize=gpu_prefetch + 1)
        self.slots = [_Slot() for _ in range(gpu_prefetch + 1)] if self.async_upload else []
        for slot in self.slots:
            self.free.put(slot)
        self.stop = threading.Event()
        self.worker = None
        self.copy_stream = None
        self.active = None
        self.pinned = True

    def _submit(self):
        index = self.scene.train_ids[
            torch.randint(len(self.scene.train_ids), (), generator=self.sampler).item()
        ]
        self.pending.append((index, self.executor.submit(self.scene.load, index, "cpu", True)))
        self.remaining -= 1

    def _next_cpu(self):
        index, future = self.pending.popleft()
        sample = future.result()
        if self.remaining and not self.stop.is_set():
            self._submit()
        return index, sample

    def _put(self, target, value):
        while not self.stop.is_set():
            try:
                target.put(value, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _get(self, source):
        while not self.stop.is_set():
            try:
                return source.get(timeout=0.1)
            except queue.Empty:
                pass
        return None

    def _stage_tensor(self, slot, key, value):
        host = slot.host.get(key)
        if host is None or host.shape != value.shape or host.dtype != value.dtype:
            try:
                host = torch.empty_like(value, device="cpu", pin_memory=self.pinned)
            except RuntimeError:
                if not self.pinned:
                    raise
                logger.warning("固定内存分配失败，输入上传回退到普通主机内存")
                self.pinned = False
                host = torch.empty_like(value, device="cpu")
            slot.host[key] = host
        host.copy_(value)
        dtype = torch.float32 if key == "pixels" else value.dtype
        gpu = slot.gpu.get(key)
        if gpu is None or gpu.shape != value.shape or gpu.dtype != dtype:
            gpu = torch.empty(value.shape, dtype=dtype, device=self.device)
            slot.gpu[key] = gpu
        if key == "pixels":
            if slot.upload_pixels is None or slot.upload_pixels.shape != value.shape:
                slot.upload_pixels = torch.empty_like(value, device=self.device)
            slot.upload_pixels.copy_(host, non_blocking=host.is_pinned())
            gpu.copy_(slot.upload_pixels).div_(255)
        else:
            gpu.copy_(host, non_blocking=host.is_pinned())
        return gpu

    def _produce(self):
        try:
            torch.cuda.set_device(self.device)
            with torch.no_grad(), torch.cuda.stream(self.copy_stream):
                for _ in range(self.steps):
                    slot = self._get(self.free)
                    if slot is None:
                        return
                    index, sample = self._next_cpu()
                    if self.stop.is_set():
                        return
                    # CPU must not overwrite pinned storage while a previous H2D reads it.
                    if slot.ready is not None:
                        slot.ready.synchronize()
                    # GPU storage can only be overwritten after the consumer's backward.
                    if slot.consumed is not None:
                        self.copy_stream.wait_event(slot.consumed)
                    uploaded = {
                        k: self._stage_tensor(slot, k, v) if isinstance(v, torch.Tensor) else v
                        for k, v in sample.items()
                    }
                    slot.index, slot.sample = index, uploaded
                    if slot.ready is None:
                        slot.ready = torch.cuda.Event()
                    slot.ready.record(self.copy_stream)
                    if not self._put(self.ready, slot):
                        return
        except BaseException as error:
            self._put(self.ready, error)

    def load(self, index, device):
        if self.executor is None:
            return self.scene.load(index, device)
        if not self.async_upload:
            expected, sample = self._next_cpu()
            if expected != index:
                raise RuntimeError("Input prefetch order differs from training sampler")
            sample = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample.items()
            }
            sample["pixels"] = sample["pixels"].float().div_(255)
            return sample
        if self.active is not None:
            raise RuntimeError("Previous input must be released after backward before loading next")
        slot = self._get(self.ready)
        if isinstance(slot, BaseException):
            raise slot
        if slot is None:
            raise RuntimeError("Input pipeline stopped")
        self.active = slot
        if slot.index != index:
            raise RuntimeError("GPU prefetch order differs from training sampler")
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(slot.ready)
        for value in slot.sample.values():
            if isinstance(value, torch.Tensor):
                value.record_stream(stream)
        return slot.sample

    def release(self):
        """Called only after all training and logging operations using this image are enqueued."""
        if self.active is None:
            return
        slot = self.active
        if slot.consumed is None:
            slot.consumed = torch.cuda.Event()
        slot.consumed.record(torch.cuda.current_stream(self.device))
        self.active = None
        self.free.put_nowait(slot)

    def __enter__(self):
        try:
            if self.executor:
                for _ in range(min(self.steps, self.prefetch)):
                    self._submit()
            if self.async_upload:
                self.copy_stream = torch.cuda.Stream(device=self.device)
                self.worker = threading.Thread(
                    target=self._produce, name="image-upload", daemon=True
                )
                self.worker.start()
            logger.info(
                "输入流水线 | %s | CPU预取=%s | GPU就绪上限=%s",
                "异步 CUDA 上传" if self.async_upload else "同步上传",
                self.prefetch if self.executor else 0,
                self.ready.maxsize if self.async_upload else 0,
            )
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        self.stop.set()
        if self.worker:
            self.worker.join()
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
        # Drain outstanding DMA before releasing host buffers, including exception paths.
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        for slot in self.slots:
            if slot.consumed is not None:
                slot.consumed.synchronize()
        self.slots.clear()
