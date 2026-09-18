"""Human-readable stages and progress, with a persistent log from startup."""

import logging
import sys
import threading
import time
from contextlib import contextmanager

from tqdm import tqdm

logger = logging.getLogger("geosungs")
logger.setLevel(logging.INFO)
logger.propagate = False


class ConsoleHandler(logging.Handler):
    def emit(self, record):
        tqdm.write(self.format(record), file=sys.stderr)


@contextmanager
def reporting(path):
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    console = ConsoleHandler()
    disk = logging.FileHandler(path, encoding="utf-8")
    for handler in (console, disk):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        yield
    except KeyboardInterrupt:
        logger.warning("用户中断运行；仅已保存的检查点可用于恢复")
        raise
    except Exception:
        logger.exception("运行失败")
        raise
    finally:
        for handler in (console, disk):
            logger.removeHandler(handler)
            handler.close()


@contextmanager
def stage(name):
    started = time.monotonic()
    logger.info("开始 | %s", name)
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(15):
            logger.info("进行中 | %s | 已用 %.1fs", name, time.monotonic() - started)

    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        yield
    except BaseException:
        logger.error("未完成 | %s | 已用 %.1fs", name, time.monotonic() - started)
        raise
    else:
        logger.info("完成 | %s | 耗时 %.1fs", name, time.monotonic() - started)
    finally:
        stop.set()
        worker.join()


def progress(items=None, *, desc, total=None, initial=0, unit="项"):
    return tqdm(
        items,
        desc=desc,
        total=total,
        initial=initial,
        unit=unit,
        dynamic_ncols=True,
        mininterval=0.5,
        disable=not sys.stderr.isatty(),
    )
