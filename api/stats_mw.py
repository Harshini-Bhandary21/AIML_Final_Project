"""Tiny request-statistics collector used by /metrics and the Deploy page (latency percentiles, counts)."""
import time
from collections import deque

import numpy as np


class Stats:
    def __init__(self) -> None:
        self.start = time.time()
        self.total = 0
        self.errors = 0
        self.lat: deque[float] = deque(maxlen=2000)

    def uptime(self) -> int:
        return int(time.time() - self.start)

    def percentiles(self) -> tuple[float, float]:
        if not self.lat:
            return 0.0, 0.0
        a = np.array(self.lat)
        return float(np.percentile(a, 50)), float(np.percentile(a, 95))


STATS = Stats()
