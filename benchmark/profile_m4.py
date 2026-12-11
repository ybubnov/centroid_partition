"""Profiles the training of centroid_partition on macOS, and writes profile.txt."""

import os
import subprocess
import time

import centroid_partition
import numpy as np

rng = np.random.default_rng(1)
x = rng.integers(0, 256, size=(1_000_000, 128)).astype(np.float32)

print("centroid_partition", centroid_partition.__version__, flush=True)
subprocess.run(["sysctl", "hw.perflevel0.l2cachesize", "hw.perflevel0.cpusperl2"], check=True)

# The profiler of macOS samples the stacks of every thread for 20 seconds of the training.
sampler = subprocess.Popen(["sample", str(os.getpid()), "20", "-file", "profile.txt"])
start = time.perf_counter()
centroid_partition.EMeans(16384, n_epochs=3, random_state=0).fit(x)
print(f"training: {time.perf_counter() - start:.1f} s", flush=True)
sampler.wait()
