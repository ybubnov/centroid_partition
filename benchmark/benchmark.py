# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

"""Benchmark of E-Means: centroid_partition against faiss.

Runs all the datasets, or one of them, and prints a report in reStructuredText::

    python benchmark/benchmark.py > report.rst
    python benchmark/benchmark.py ssnpp --seeds 5 > report.rst
"""

from __future__ import annotations

import abc
import argparse
import datetime
import hashlib
import logging
import math
import os
import platform
import statistics
import string
import subprocess
import textwrap
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans

import centroid_partition
from centroid_partition import EMeans


@dataclass(frozen=True)
class Dataset:
    """A dataset of the E-Means paper (https://arxiv.org/abs/2611.09501).

    The files are in the ``bin`` format of the BigANN challenge: two int32 numbers, the number of
    the vectors and the dimensionality, followed by the rows of the vectors.
    """

    name: str
    dtype: type
    base_url: str
    # Without the queries, the held-out vectors are the ones after the training ones.
    queries_url: str | None = None
    size: int = 1_000_000
    test_size: int = 10_000

    @property
    def clusters(self) -> int:
        """16 * sqrt(size) rounded to a power of two, as in the paper."""
        return 2 ** round(math.log2(16 * math.sqrt(self.size)))

    @classmethod
    def catalog(cls) -> list[Dataset]:
        bigann = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks"
        deep = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP"
        spacev = "https://bigger-ann.s3.amazonaws.com/spacev-1b"
        return [
            cls(
                name="sift",
                dtype=np.uint8,
                base_url=f"{bigann}/bigann/base.1B.u8bin",
                queries_url=f"{bigann}/bigann/query.public.10K.u8bin",
            ),
            cls(
                name="deep",
                dtype=np.float32,
                base_url=f"{deep}/base.1B.fbin",
                queries_url=f"{deep}/query.public.10K.fbin",
            ),
            cls(
                name="spacev",
                dtype=np.int8,
                base_url=f"{spacev}/base.1B.i8bin",
            ),
            cls(
                name="ssnpp",
                dtype=np.uint8,
                base_url=f"{bigann}/FB_ssnpp_database.u8bin",
                queries_url=f"{bigann}/FB_ssnpp_public_queries.u8bin",
            ),
        ]


class DatasetLoader:
    """Downloads the vectors of a dataset over HTTP."""

    log = logging.getLogger("benchmark")

    def load(self, dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
        """The training and the held-out vectors of the dataset, as float32."""
        if dataset.queries_url is None:
            rows = self._rows(dataset.base_url, dataset.dtype, dataset.size + dataset.test_size)
            return rows[: dataset.size], rows[dataset.size :]
        return (
            self._rows(dataset.base_url, dataset.dtype, dataset.size),
            self._rows(dataset.queries_url, dataset.dtype, dataset.test_size),
        )

    def _rows(self, url: str, dtype: type, count: int) -> np.ndarray:
        content = self._fetch(url, dtype, count)
        _, dim = np.frombuffer(content, dtype=np.int32, count=2)
        rows: np.ndarray = np.frombuffer(content, dtype=dtype, offset=8)
        return rows.reshape(count, dim).astype(np.float32)

    def _fetch(self, url: str, dtype: type, count: int) -> bytes:
        """The head of the file with ``count`` vectors: the header and the rows."""
        _, dim = np.frombuffer(self._request(url, 8), dtype=np.int32)
        size = 8 + count * int(dim) * np.dtype(dtype).itemsize

        self.log.info("downloading %.0f MiB of %s", size / 2**20, url)
        content = self._request(url, size)
        if len(content) != size:
            raise RuntimeError(f"{url}: the download is incomplete")
        return content

    def _request(self, url: str, size: int) -> bytes:
        request = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            # The files have hundreds of gigabytes, so the whole file must never be downloaded.
            if response.status != 206:
                raise RuntimeError(f"{url} does not support range requests")
            return response.read()


class CachedDatasetLoader(DatasetLoader):
    """Keeps the downloaded files in a local directory, so that they are downloaded once."""

    def __init__(self, directory: Path):
        self.directory = directory

    def _fetch(self, url: str, dtype: type, count: int) -> bytes:
        digest = hashlib.sha1(url.encode()).hexdigest()[:8]
        path = self.directory / f"{digest}-{url.rsplit('/', 1)[-1]}.{count}"
        if path.exists():
            return path.read_bytes()

        content = super()._fetch(url, dtype, count)

        # The file appears under its name only when it is complete.
        self.directory.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(content)
        part.replace(path)
        return content


class Method(abc.ABC):
    name: str

    def __init__(self, epochs: int):
        self.epochs = epochs

    @abc.abstractmethod
    def fit(self, x: np.ndarray, clusters: int, seed: int) -> np.ndarray:
        """Trains the centroids on the points."""


class FaissLloyd(Method):
    """The k-means of Lloyd, whose iteration is an epoch: a pass over the points."""

    name = "faiss Lloyd"

    def fit(self, x: np.ndarray, clusters: int, seed: int) -> np.ndarray:
        # By default faiss trains on a sample of 256 points per cluster, so it is switched off.
        model = faiss.Kmeans(
            x.shape[1], clusters, niter=self.epochs, seed=seed, max_points_per_centroid=len(x)
        )
        model.train(x)
        return np.asarray(model.centroids)


class CentroidPartitionEMeans(Method):
    name = "centroid_partition E-Means"

    def fit(self, x: np.ndarray, clusters: int, seed: int) -> np.ndarray:
        model = EMeans(clusters, n_epochs=self.epochs, random_state=seed)
        return model.fit(x).cluster_centers_


class FaissEMeans(Method):
    name = "faiss E-Means"

    def fit(self, x: np.ndarray, clusters: int, seed: int) -> np.ndarray:
        model = NumpyEmeans(x.shape[1], clusters, nepochs=self.epochs, seed=seed)
        centroids, _ = model.train(x)
        return centroids


@dataclass
class Result:
    """The measurements of a method on a dataset, one for every seed."""

    dataset: Dataset
    dim: int
    method: Method
    times: list[float] = field(default_factory=list)  # of the training, in seconds
    errors: list[float] = field(default_factory=list)  # held-out mean squared error


class Benchmark:
    log = logging.getLogger("benchmark")

    def __init__(self, loader: DatasetLoader, methods: Sequence[Method], seeds: int):
        self.loader = loader
        self.methods = methods
        self.seeds = seeds

    def run(self, dataset: Dataset) -> list[Result]:
        x, queries = self.loader.load(dataset)
        return [self._measure(dataset, method, x, queries) for method in self.methods]

    def _measure(
        self, dataset: Dataset, method: Method, x: np.ndarray, queries: np.ndarray
    ) -> Result:
        result = Result(dataset, x.shape[1], method)
        for seed in range(self.seeds):
            label = f"{dataset.name}, {method.name}, {method.epochs} epochs"
            run = f"{label}, seed {seed + 1} of {self.seeds}"
            self.log.info("%s: running, %d left after it", run, self.seeds - seed - 1)

            start = time.perf_counter()
            centroids = method.fit(x, dataset.clusters, seed)
            result.times.append(time.perf_counter() - start)

            # Every method is scored by the same exact search.
            distances, _ = faiss.knn(queries, centroids, 1)
            result.errors.append(float(distances.mean(dtype=np.float64)))

            self.log.info("%s: done in %.2f s, mse %.5g", run, result.times[-1], result.errors[-1])
        return result


class Report:
    """The results as a document in reStructuredText."""

    template: Final = """\
        $title
        $underline

        :Date: $date
        :Processor: $processor
        :Operating system: $system
        :faiss: $faiss
        :centroid_partition: $centroid_partition
        :Seeds: $seeds

        Mean ± standard deviation over the seeds. The time is of the training only,
        the error is the mean squared distance of the held-out vectors to the nearest centroid.
        An epoch of Lloyd is one of its iterations.

        .. list-table::
           :header-rows: 1

           * - Dataset
             - Points
             - Dimension
             - Clusters
             - Method
             - Epochs
             - Time, s
             - Test MSE
        $rows"""

    def __init__(self, results: Sequence[Result], seeds: int, date: datetime.date | None = None):
        self.results = results
        self.seeds = seeds
        self.date = date or self.today()

    @staticmethod
    def today() -> datetime.date:
        """The current date in UTC."""
        return datetime.datetime.now(datetime.UTC).date()

    def render(self) -> str:
        template = string.Template(textwrap.dedent(self.template))
        processor = self._processor()
        # The kernel of macOS is Darwin, which is the name that Python returns for it.
        system = platform.system().replace("Darwin", "macOS")
        title = f"E-Means benchmark, v{centroid_partition.__version__}, {processor}, {system}"
        return template.substitute(
            title=title,
            underline="=" * len(title),
            date=self.date.isoformat(),
            processor=f"{processor} ({os.cpu_count()} logical CPUs)",
            system=system,
            faiss=faiss.__version__,
            centroid_partition=centroid_partition.__version__,
            seeds=self.seeds,
            rows="\n".join(self._row(result) for result in self.results),
        )

    def _summary(self, values: Sequence[float], mean_format: str, deviation_format: str) -> str:
        mean = format(statistics.mean(values), mean_format)
        # A single measurement has no deviation.
        if len(values) < 2:
            return mean
        return f"{mean} ± {format(statistics.stdev(values), deviation_format)}"

    def _row(self, result: Result) -> str:
        """A row of the table, with the cells in the order of the header in the template."""
        cells = [
            result.dataset.name,
            f"{result.dataset.size:,}",
            str(result.dim),
            f"{result.dataset.clusters:,}",
            result.method.name,
            str(result.method.epochs),
            self._summary(result.times, ".1f", ".1f"),
            self._summary(result.errors, ".5g", ".2g"),
        ]
        return "\n".join([f"   * - {cells[0]}", *(f"     - {cell}" for cell in cells[1:])])

    def _processor(self) -> str:
        if platform.system() == "Darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.check_output(command, text=True).strip()

        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        return platform.processor() or platform.machine()


def main() -> None:
    catalog = {dataset.name: dataset for dataset in Dataset.catalog()}

    parser = argparse.ArgumentParser(description="Benchmark of E-Means.")
    parser.add_argument("dataset", nargs="?", choices=catalog, help="all of them by default")
    parser.add_argument("--seeds", type=int, default=3, help="runs of every method (default: 3)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    benchmark = Benchmark(
        loader=CachedDatasetLoader(Path.home() / ".cache" / "centroid_partition" / "benchmark"),
        methods=[
            CentroidPartitionEMeans(epochs=3),
            FaissEMeans(epochs=3),
            CentroidPartitionEMeans(epochs=5),
            FaissEMeans(epochs=5),
            FaissLloyd(epochs=25),
        ],
        seeds=args.seeds,
    )
    # Taken before the runs, which can last into another day.
    launched = Report.today()
    datasets = [catalog[args.dataset]] if args.dataset else catalog.values()
    results = [result for dataset in datasets for result in benchmark.run(dataset)]
    print(Report(results, benchmark.seeds, launched).render())


if __name__ == "__main__":
    main()
