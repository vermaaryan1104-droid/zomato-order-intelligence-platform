from collections import deque
from threading import Lock

import numpy as np


class PredictionMonitor:
    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0

        self.latencies = deque(maxlen=1000)
        self.cancel_flags = deque(maxlen=100)

        self.lock = Lock()

    def record_prediction(self, latency_ms, cancel_flag=None):
        with self.lock:
            self.total_predictions += 1
            self.latencies.append(float(latency_ms))

            if cancel_flag is not None:
                self.cancel_flags.append(bool(cancel_flag))

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def snapshot(self):
        with self.lock:
            latencies = list(self.latencies)
            flags = list(self.cancel_flags)

            if latencies:
                latency_stats = {
                    "p50_ms": round(float(np.percentile(latencies, 50)), 3),
                    "p95_ms": round(float(np.percentile(latencies, 95)), 3),
                    "p99_ms": round(float(np.percentile(latencies, 99)), 3),
                }
            else:
                latency_stats = {
                    "p50_ms": 0.0,
                    "p95_ms": 0.0,
                    "p99_ms": 0.0,
                }

            flagged_share = (
                sum(flags) / len(flags) if flags else 0.0
            )

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flagged_share_last_100": round(flagged_share, 4),
                "cancel_observations": len(flags),
                "latency_ms": latency_stats,
                "latency_observations": len(latencies),
            }


monitor = PredictionMonitor()
