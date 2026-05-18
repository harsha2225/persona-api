import atexit
import logging
import os
import resource
import shutil
import socket
import subprocess
import sys
from functools import partial
from typing import Any

LOGGER = logging.getLogger(__name__)

def sizeof_fmt(num, suffix="B"):
    for unit in ["", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "Zi"]:
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f}Yi{suffix}"


def log_peak_memory(msg: str):
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    nbytes = n if sys.platform == "darwin" else n * 1024
    LOGGER.info("cpu peak memory: %s: %s", msg, sizeof_fmt(nbytes))
    try:
        import torch

        nbytes = torch.cuda.max_memory_allocated(device=None)
        LOGGER.info("gpu peak memory: %s: %s", msg, sizeof_fmt(nbytes))
    except ImportError:
        pass

def init_logging(log_file, log_level, log_peak_mem=False):
    if isinstance(log_level, str):
        log_level = log_level.upper()
    logging.getLogger().setLevel(log_level)
    format_str = "{asctime}:{levelname}:{filename}:{lineno}:{message}"
    log_formatter = logging.Formatter(format_str, style="{")
    root_logger = logging.getLogger()
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_formatter)
    root_logger.addHandler(console_handler)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf8")
        file_handler.setFormatter(log_formatter)
        root_logger.addHandler(file_handler)
        logging.info("Logging to %s", log_file)
    if log_peak_mem:
        atexit.register(partial(log_peak_memory, "atexit"))
