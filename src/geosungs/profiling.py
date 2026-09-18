"""Opt-in tracing of a bounded window in the user's normal training run."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch

from .progress import logger


class TrainingProfile:
    def __init__(self, output, start=1100, steps=0):
        self.directory = Path(output) / "profile"
        self.start = start
        self.steps = steps
        self.profiler = None
        self.recorded = 0

    def begin_step(self, step):
        if self.steps and step == self.start:
            logger.info("开始记录训练性能 | 更新索引=%s | 步数=%s", step, self.steps)
            self.profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            self.profiler.start()

    def region(self, name):
        return torch.profiler.record_function("train/" + name) if self.profiler else nullcontext()

    def end_step(self):
        if self.profiler is not None:
            self.recorded += 1
            self.profiler.step()
            if self.recorded >= self.steps:
                self.finish()

    def finish(self):
        if self.profiler is None:
            return
        profiler, self.profiler = self.profiler, None
        profiler.stop()
        self.directory.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(self.directory / "trace.json"))
        events = profiler.key_averages()
        (self.directory / "operators.txt").write_text(
            f"Recorded training steps: {self.recorded}\n\n"
            + events.table(sort_by="self_device_time_total", row_limit=80)
            + "\n\nCPU operator time:\n"
            + events.table(sort_by="self_cpu_time_total", row_limit=80),
            encoding="utf-8",
        )
        stages = [
            {
                "stage": event.key,
                "calls": event.count,
                "cpu_total_ms": event.cpu_time_total / 1000,
                "device_total_ms": event.device_time_total / 1000,
            }
            for event in events
            if event.key.startswith("train/")
        ]
        (self.directory / "stages.json").write_text(
            json.dumps(
                {"start_update": self.start, "recorded_steps": self.recorded, "stages": stages},
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("性能记录已保存 | %s | 采集期间的速度含 profiler 开销", self.directory)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            self.finish()
        else:
            try:
                self.finish()
            except Exception:
                logger.exception("保存性能记录失败（保留原训练异常）")
