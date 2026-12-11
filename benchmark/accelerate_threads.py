import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def measure(points, threads, calls):
    x = np.ones((points, 128), np.float32)
    c = np.ones((1024, 128), np.float32)

    def run(_):
        for _ in range(calls):
            x @ c.T

    with ThreadPoolExecutor(threads) as pool:
        start = time.perf_counter()
        list(pool.map(run, range(threads)))
        elapsed = time.perf_counter() - start

    flops = 2 * threads * calls * points * 1024 * 128
    print(f"{points:5} points, {threads:2} threads: {flops / elapsed / 1e9:6.0f} GFLOP/s")


measure(4096, 1, 200)  # one large call at a time, as faiss does
for threads in (1, 2, 4, 10):
    measure(256, threads, 1000)  # small calls from every thread, as centroid_partition does
