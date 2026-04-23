"""Timing functions."""

import time as _time


def timeit(message):
    """Time a method in bempp_cl."""
    pass


# pylint: disable=too-few-public-methods
class Timer:
    """Context manager to measure time in bempp_cl."""

    def __init__(self):
        """Construct."""
        self.start = 0
        self.end = 0
        self.interval = 0

    def __enter__(self):
        """Enter."""
        self.start = _time.time()
        return self

    def __exit__(self, *args):
        """Exit."""
        self.end = _time.time()
        self.interval = self.end - self.start
