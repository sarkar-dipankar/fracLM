"""
Utility functions for performance monitoring and optimization.
"""

import time
import functools
import logging
from typing import Callable, Any
import psutil
import gc

logger = logging.getLogger(__name__)


def timeit(func: Callable) -> Callable:
    """Decorator to measure function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger.debug(f"{func.__name__} took {end_time - start_time:.4f} seconds")
        return result
    return wrapper


def memory_usage() -> dict:
    """Get current memory usage statistics."""
    process = psutil.Process()
    memory_info = process.memory_info()
    return {
        'rss': memory_info.rss / 1024 / 1024,  # MB
        'vms': memory_info.vms / 1024 / 1024,  # MB
        'percent': process.memory_percent()
    }


def log_memory_usage(context: str = ""):
    """Log current memory usage."""
    usage = memory_usage()
    logger.info(f"Memory usage {context}: RSS={usage['rss']:.1f}MB, "
                f"VMS={usage['vms']:.1f}MB, Percent={usage['percent']:.1f}%")


def force_gc():
    """Force garbage collection and log results."""
    before = memory_usage()
    collected = gc.collect()
    after = memory_usage()
    freed = before['rss'] - after['rss']
    logger.debug(f"GC collected {collected} objects, freed {freed:.1f}MB")


class PerformanceMonitor:
    """Context manager for monitoring performance of code blocks."""

    def __init__(self, name: str, log_memory: bool = False):
        self.name = name
        self.log_memory = log_memory
        self.start_time = None
        self.start_memory = None

    def __enter__(self):
        self.start_time = time.time()
        if self.log_memory:
            self.start_memory = memory_usage()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        logger.info(f"{self.name} completed in {duration:.4f} seconds")

        if self.log_memory and self.start_memory:
            end_memory = memory_usage()
            memory_diff = end_memory['rss'] - self.start_memory['rss']
            logger.info(f"{self.name} memory change: {memory_diff:+.1f}MB")


def profile_function(func: Callable, *args, **kwargs) -> tuple:
    """Profile a function call and return (result, timing_info)."""
    start_time = time.time()
    start_memory = memory_usage()

    result = func(*args, **kwargs)

    end_time = time.time()
    end_memory = memory_usage()

    timing_info = {
        'duration': end_time - start_time,
        'memory_start': start_memory,
        'memory_end': end_memory,
        'memory_diff': end_memory['rss'] - start_memory['rss']
    }

    return result, timing_info


class BatchProcessor:
    """Utility for processing large datasets in batches to manage memory."""

    def __init__(self, batch_size: int = 1000, log_progress: bool = True):
        self.batch_size = batch_size
        self.log_progress = log_progress

    def process(self, data: list, processor_func: Callable, *args, **kwargs) -> list:
        """Process data in batches using the given processor function."""
        results = []
        total_batches = (len(data) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(data), self.batch_size):
            batch = data[i:i + self.batch_size]
            batch_num = (i // self.batch_size) + 1

            if self.log_progress:
                logger.info(f"Processing batch {batch_num}/{total_batches}")

            with PerformanceMonitor(f"Batch {batch_num}", log_memory=True):
                batch_results = processor_func(batch, *args, **kwargs)
                results.extend(batch_results)

            # Force garbage collection between batches
            if batch_num % 10 == 0:
                force_gc()

        return results