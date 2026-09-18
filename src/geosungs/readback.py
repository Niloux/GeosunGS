"""Bounded, ordered metric readback; correctness checks stay in the training loop."""

from collections import deque

import torch

from .progress import logger


class MetricReadback:
    def __init__(self, publish, capacity=4):
        self.publish = publish
        self.free = deque({} for _ in range(capacity))
        self.pending = deque()
        self.pinned = True

    def submit(self, values, metadata):
        self.poll()
        if not self.free:
            # Preserve every scheduled log record; bounded backpressure, no drops.
            self.poll(wait=True)
        slot = self.free.popleft()
        packed = torch.stack([v.detach().reshape(()) for v in values.values()])
        host = slot.get("host")
        if host is None or host.shape != packed.shape or host.dtype != packed.dtype:
            try:
                host = torch.empty_like(packed, device="cpu", pin_memory=self.pinned)
            except RuntimeError:
                if not self.pinned:
                    raise
                self.pinned = False
                logger.warning("指标固定内存分配失败，回退同步回读")
                host = torch.empty_like(packed, device="cpu")
        if host.is_pinned() and packed.is_cuda:
            host.copy_(packed, non_blocking=True)
            event = slot.get("event")
            if event is None:
                event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(packed.device))
        else:
            host.copy_(packed)
            event = None
        # Retain device source and pinned destination until DMA completes.
        slot.update(host=host, event=event, packed=packed, names=tuple(values), metadata=metadata)
        self.pending.append(slot)

    def poll(self, wait=False):
        while self.pending:
            slot = self.pending[0]
            event = slot["event"]
            if event is not None:
                if wait:
                    event.synchronize()
                elif not event.query():
                    break
            self.pending.popleft()
            row = {
                **slot["metadata"],
                **dict(zip(slot["names"], slot["host"].tolist(), strict=True)),
            }
            slot.pop("packed")
            slot.pop("metadata")
            self.free.append(slot)
            self.publish(row)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            self.poll(wait=True)
        else:
            try:
                self.poll(wait=True)
            except Exception:
                logger.exception("回收指标缓冲失败（保留原训练异常）")
