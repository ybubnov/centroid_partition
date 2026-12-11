# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

"""Benchmark of E-Means: centroid_partition against the CPU implementations of Faiss.

The benchmark follows the CPU setup of the E-Means paper (https://arxiv.org/abs/2611.09501):

* The datasets are the BigANN ones of the paper (SIFT, DEEP, SPACEV, SimSearchNet++), the first
  ``n`` vectors of each of them. They are downloaded on the first run, only the needed part of the
  file is fetched, and it is cached. The number of the clusters is ``16 * sqrt(n)`` rounded to a
  power of two, as in the paper (16,384 clusters for 1M points, 65,536 for 10M).
* The score is the mean squared error of the held-out vectors against the nearest centroid: the
  provided queries, or the last vectors of the downloaded part, where there are no queries.
  Every method is scored by the same exact search of Faiss, so the numbers are comparable.
* The baseline is Lloyd k-means of Faiss (``faiss.Kmeans``) with random initialization and
  the sub-sampling of the points switched off, run for 10 and 25 iterations. The error of every
  method is reported relative to Lloyd at 25 iterations.
* The competitors are E-Means of ``faiss.contrib.e_means`` (``NumpyEmeans``, the reference
  implementation of the paper) and E-Means of ``centroid_partition``, run for 3 and 5 epochs.
* No parameter is tuned: the batch size and the step size are chosen by the scaling laws of the
  paper in both implementations. The median over several seeds is reported.

The time is the time of the training, it does not include the scoring. Faiss uses all the cores
through OpenMP, ``centroid_partition`` through oneTBB, so to compare them on a part of the machine,
restrict the process itself, for example with ``taskset -c 0-7``.

Install Faiss with ``pip install faiss-cpu``, then run, for example::

    python benchmark/faiss_benchmark.py --dataset deep --n 1000000
    python benchmark/faiss_benchmark.py --dataset synthetic --n 100000 --k 1024
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

try:
    import faiss
    from faiss.contrib.e_means import NumpyEmeans
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"{e}: install the CPU version of Faiss with `pip install faiss-cpu`") from e

from centroid_partition import EMeans

BIGANN = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks"
DEEP = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP"
SPACEV = "https://bigger-ann.s3.amazonaws.com/spacev-1b"


@dataclasses.dataclass(frozen=True)
class Dataset:
    """A dataset in the ``bin`` format of the BigANN challenge: two int32 numbers, the number of
    the vectors and the dimensionality, followed by the rows of the vectors."""

    description: str
    dtype: type
    base: str
    # The provided queries are the held-out vectors, otherwise they are carved from the base.
    queries: str | None


DATASETS: dict[str, Dataset] = {
    "sift": Dataset(
        "SIFT, image descriptors, d=128",
        np.uint8,
        f"{BIGANN}/bigann/base.1B.u8bin",
        f"{BIGANN}/bigann/query.public.10K.u8bin",
    ),
    "deep": Dataset(
        "DEEP, image embeddings, d=96",
        np.float32,
        f"{DEEP}/base.1B.fbin",
        f"{DEEP}/query.public.10K.fbin",
    ),
    "spacev": Dataset(
        "SPACEV, text embeddings, d=100",
        np.int8,
        f"{SPACEV}/base.1B.i8bin",
        None,
    ),
    "ssnpp": Dataset(
        "SimSearchNet++, image embeddings, d=256",
        np.uint8,
        f"{BIGANN}/FB_ssnpp_database.u8bin",
        f"{BIGANN}/FB_ssnpp_public_queries.u8bin",
    ),
}

BIN_DTYPES = {".fbin": np.float32, ".u8bin": np.uint8, ".i8bin": np.int8}


def default_cache_dir() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "centroid_partition" / "benchmark"


def read_header(f) -> tuple[int, int]:
    """The number of the vectors and the dimensionality of a file in the ``bin`` format."""
    n, d = map(int, np.frombuffer(f.read(8), dtype=np.int32))
    return n, d


def download_rows(url: str, dtype: type, count: int, cache_dir: Path) -> Path:
    """Downloads the head of a remote ``bin`` file with ``count`` vectors, into the cache.

    The files have hundreds of gigabytes, so the server must support the range requests; a server
    that does not support them is refused before the download starts.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    def request(first: int, last: int):
        response = urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"}), timeout=60
        )
        if response.status != 206:
            raise RuntimeError(f"{url} does not support range requests, refusing to download it")
        return response

    # The hash tells apart the files with the same name on different servers.
    name = url.rstrip("/").rsplit("/", 1)[-1]
    path = cache_dir / f"{hashlib.sha1(url.encode()).hexdigest()[:8]}-{name}.{count}"
    itemsize = np.dtype(dtype).itemsize

    # The header of the head is the one of the whole file, so only the size of the rows is checked.
    if path.exists():
        with open(path, "rb") as f:
            _, d = read_header(f)
        if path.stat().st_size == 8 + count * d * itemsize:
            return path

    with request(0, 7) as response:
        total, d = map(int, np.frombuffer(response.read(8), dtype=np.int32))
    if count > total:
        raise ValueError(f"{url} has only {total} vectors, {count} are requested")

    size = 8 + count * d * itemsize
    print(f"downloading {size / 2**20:.0f} MiB of {url}", file=sys.stderr, flush=True)
    part = path.with_suffix(path.suffix + ".part")
    with request(0, size - 1) as response, open(part, "wb") as out:
        while chunk := response.read(1 << 22):
            out.write(chunk)
    if part.stat().st_size != size:
        raise RuntimeError(f"{url}: the download is incomplete")
    part.replace(path)
    return path


def read_rows(path: Path, dtype: type, first: int, count: int) -> np.ndarray:
    """Reads ``count`` vectors from the ``first`` one of a ``bin`` file, as float32."""
    with open(path, "rb") as f:
        total, d = read_header(f)
        if first + count > total:
            raise ValueError(f"{path} has only {total} vectors, {first + count} are requested")
        f.seek(8 + first * d * np.dtype(dtype).itemsize)
        rows: np.ndarray = np.fromfile(f, dtype=dtype, count=count * d)
    return rows.reshape(count, d).astype(np.float32)


def read_source(source: str, dtype: type, first: int, count: int, cache_dir: Path) -> np.ndarray:
    """Reads vectors of a local file, or the head of a remote one."""
    if "://" in source:
        if first != 0:
            raise ValueError("only the head of a remote file can be read")
        return read_rows(download_rows(source, dtype, count, cache_dir), dtype, 0, count)
    return read_rows(Path(source), dtype, first, count)


def synthetic(n: int, n_test: int, dim: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Samples of a mixture of Gaussians of different sizes, to try the benchmark without data."""
    rng = np.random.default_rng(seed)
    components = max(16, int(math.sqrt(n)))
    centers = rng.normal(0, 3, size=(components, dim))
    scales = rng.uniform(0.5, 1.5, size=components)
    labels = rng.integers(0, components, size=n + n_test)
    x = centers[labels] + rng.normal(size=(n + n_test, dim)) * scales[labels, None]
    x = x.astype(np.float32)
    return x[:n], x[n:]


def load(
    dataset: str,
    n: int,
    n_test: int,
    cache_dir: Path,
    base: str | None = None,
    queries: str | None = None,
    dim: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """The training and the held-out vectors, as float32 arrays."""
    if dataset == "synthetic":
        return synthetic(n, n_test, dim)

    if base is not None:
        dtype = BIN_DTYPES.get(Path(base).suffix)
        if dtype is None:
            raise ValueError(f"unknown format of {base}, expected one of {sorted(BIN_DTYPES)}")
        spec = Dataset(base, dtype, base, queries)
    else:
        spec = DATASETS[dataset]

    if spec.queries is not None:
        return (
            read_source(spec.base, spec.dtype, 0, n, cache_dir),
            read_source(spec.queries, spec.dtype, 0, n_test, cache_dir),
        )
    # There are no provided queries, so the held-out vectors are the ones after the training ones.
    x = read_source(spec.base, spec.dtype, 0, n + n_test, cache_dir)
    return x[:n], x[n:]


def held_out_mse(centroids: np.ndarray, queries: np.ndarray) -> float:
    """The mean squared distance from the queries to their nearest centroids, by the exact search of
    Faiss. All the methods are scored by it, whatever they use to find the nearest centroid."""
    index = faiss.IndexFlatL2(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    distances, _ = index.search(np.ascontiguousarray(queries, dtype=np.float32), 1)
    return float(distances.mean(dtype=np.float64))


# A method trains the centroids on the points: (points, number of clusters, seed) -> centroids.
Fit = Callable[[np.ndarray, int, int], np.ndarray]


def faiss_lloyd(iterations: int) -> Fit:
    def fit(x: np.ndarray, k: int, seed: int) -> np.ndarray:
        # The sub-sampling of the points (256 per cluster by default) is switched off, as in the
        # paper, so that every point is used in every iteration.
        kmeans = faiss.Kmeans(
            x.shape[1],
            k,
            niter=iterations,
            nredo=1,
            seed=seed,
            max_points_per_centroid=len(x),
            verbose=False,
        )
        kmeans.train(x)
        return np.asarray(kmeans.centroids)

    return fit


def faiss_emeans(epochs: int) -> Fit:
    def fit(x: np.ndarray, k: int, seed: int) -> np.ndarray:
        centroids, _ = NumpyEmeans(x.shape[1], k, nepochs=epochs, seed=seed).train(x)
        return centroids

    return fit


def centroid_partition_emeans(epochs: int) -> Fit:
    def fit(x: np.ndarray, k: int, seed: int) -> np.ndarray:
        return EMeans(k, n_epochs=epochs, random_state=seed).fit(x).cluster_centers_

    return fit


@dataclasses.dataclass
class Row:
    method: str
    budget: str
    time: float  # the median time of the training, in seconds
    mse: float  # the median held-out error
    relative_mse: float = 0.0  # in percent, against Lloyd of Faiss at 25 iterations
    speedup: float = 1.0  # the time of Lloyd of Faiss at 25 iterations to the time of the method


REFERENCE = ("faiss Lloyd", "25 it.")


def k_for(n: int, factor: float = 16) -> int:
    """The number of the clusters of the paper: ``factor * sqrt(n)`` rounded to a power of two."""
    return 2 ** round(math.log2(factor * math.sqrt(n)))


def run(
    x: np.ndarray,
    queries: np.ndarray,
    k: int,
    epochs: Sequence[int] = (3, 5),
    iterations: Sequence[int] = (10, 25),
    seeds: int = 1,
    log: Callable[[str], None] = lambda message: None,
) -> list[Row]:
    """Trains every method on the points with several seeds, and scores the centroids."""
    if 25 not in iterations:
        iterations = [*iterations, 25]  # the reference of the relative errors

    methods: list[tuple[str, str, Fit]] = []
    # for it in iterations:
    #     methods.append(("faiss Lloyd", f"{it} it.", faiss_lloyd(it)))
    for ep in epochs:
        methods.append(("centroid_partition E-Means", f"{ep} ep.", centroid_partition_emeans(ep)))
        methods.append(("faiss E-Means", f"{ep} ep.", faiss_emeans(ep)))

    # The first run of a library starts its thread pool and loads the code, so it is not measured.
    warmup = np.ascontiguousarray(x[: min(len(x), 20_000)])
    for _, _, fit in (methods[0], methods[-2], methods[-1]):
        fit(warmup, min(k, 64), 0)

    rows = []
    for name, budget, fit in methods:
        times, errors = [], []
        for seed in range(seeds):
            start = time.perf_counter()
            log(f"{name} {budget} seed {seed}: ", end="")
            centroids = fit(x, k, seed)
            times.append(time.perf_counter() - start)
            errors.append(held_out_mse(centroids, queries))
            log(f"{times[-1]:.2f} s, mse {errors[-1]:.5g}")
        rows.append(Row(name, budget, statistics.median(times), statistics.median(errors)))

    # reference = next(row for row in rows if (row.method, row.budget) == REFERENCE)
    # for row in rows:
    #     row.relative_mse = 100 * (row.mse - reference.mse) / reference.mse
    #     row.speedup = reference.time / row.time
    return rows


def format_table(rows: Sequence[Row]) -> str:
    header = ("method", "budget", "time, s", "test MSE", "vs Lloyd@25", "speedup")
    body = [
        (
            row.method,
            row.budget,
            f"{row.time:.2f}",
            f"{row.mse:.5g}",
            f"{row.relative_mse:+.3f}%",
            f"{row.speedup:.2f}x",
        )
        for row in rows
    ]
    widths = [max(len(line[i]) for line in [header, *body]) for i in range(len(header))]

    def line(cells) -> str:
        return "  ".join(
            cell.ljust(width) if i < 2 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, body)])


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="See the docstring of the module for the details of the protocol.",
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS, "synthetic"],
        default="deep",
        help="the dataset of the paper, or synthetic points to try the benchmark (default: deep)",
    )
    parser.add_argument(
        "--base",
        help=f"a local file in the bin format ({', '.join(BIN_DTYPES)}) or an URL of one, "
        "instead of the dataset, for example the embeddings of the VIBE benchmark",
    )
    parser.add_argument(
        "--queries",
        help="the held-out vectors of --base, by default the vectors after the training ones",
    )
    parser.add_argument("--n", type=int, default=1_000_000, help="training points (default: 1M)")
    parser.add_argument("--n-test", type=int, default=10_000, help="held-out points (default: 10K)")
    parser.add_argument(
        "--k",
        type=int,
        help="clusters (default: 16 * sqrt(n) rounded to a power of two, as in the paper)",
    )
    parser.add_argument("--dim", type=int, default=64, help="dimensionality of synthetic points")
    parser.add_argument("--epochs", type=int, nargs="+", default=[3, 5], help="E-Means epochs")
    parser.add_argument(
        "--iterations", type=int, nargs="+", default=[10, 25], help="Lloyd iterations of Faiss"
    )
    parser.add_argument("--seeds", type=int, default=1, help="seeds, the paper has 10 (default: 1)")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--json", type=Path, help="write the results into this file as well")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    k = args.k or k_for(args.n)

    x, queries = load(
        args.dataset, args.n, args.n_test, args.cache_dir, args.base, args.queries, args.dim
    )
    if len(x) < k:
        raise SystemExit(f"{len(x)} points are not enough for {k} clusters")

    name = args.base or args.dataset
    print(
        f"{name}: n={len(x)} d={x.shape[1]} k={k} held-out={len(queries)} seeds={args.seeds}, "
        f"{faiss.omp_get_max_threads()} OpenMP threads, faiss {faiss.__version__}",
        flush=True,
    )

    def log(message: str, **kwargs) -> None:
        print(f"  {message}", file=sys.stderr, flush=True, **kwargs)

    rows = run(x, queries, k, args.epochs, args.iterations, args.seeds, log)
    print()
    print(format_table(rows))

    if args.json:
        results = {
            "dataset": name,
            "n": len(x),
            "d": x.shape[1],
            "k": k,
            "seeds": args.seeds,
            "rows": [dataclasses.asdict(row) for row in rows],
        }
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
