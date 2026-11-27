# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

from importlib.metadata import PackageNotFoundError, version

from ._centroid_partition import *

try:
    __version__ = version("centroid-partition")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "EMeans",
    "__version__",
]
