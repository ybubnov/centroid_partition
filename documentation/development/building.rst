Building from source
====================

In this guide we will walk through the configuration of development environment: installation of
necessary tools and packages and configuring builds.

Obtaining source code
^^^^^^^^^^^^^^^^^^^^^

.. code:: console

   $ git clone https://github.com/ybubnov/centroid_partition
   $ cd centroid_partition

Prerequisites
^^^^^^^^^^^^^

The following tools are required to build the C++ library and its tests:

* A compiler with C++23 support.
* `CMake <https://cmake.org>`__ 3.31 or newer.
* `Ninja <https://ninja-build.org>`__, the build system the CMake presets generate the build for.
* `vcpkg <https://vcpkg.io>`__, which installs the dependencies of the library.

The Python package additionally requires Python 3.12 or newer and
`uv <https://docs.astral.sh/uv>`__, and the documentation requires
`Doxygen <https://www.doxygen.nl>`__.

Installing dependencies
^^^^^^^^^^^^^^^^^^^^^^^

The library depends on `Highway <https://github.com/google/highway>`__ for the SIMD operations and
on `oneTBB <https://github.com/uxlfoundation/oneTBB>`__ for the parallel algorithms, and the unit
tests depend on `Catch2 <https://github.com/catchorg/Catch2>`__. All of them are installed by vcpkg
from the ``vcpkg.json`` manifest during the configuration of the project, so the only thing you need
is a checkout of vcpkg, which the ``VCPKG_ROOT`` variable points to:

.. code:: console

   $ git clone https://github.com/microsoft/vcpkg $HOME/vcpkg
   $ $HOME/vcpkg/bootstrap-vcpkg.sh -disableMetrics
   $ export VCPKG_ROOT=$HOME/vcpkg

Building the library
^^^^^^^^^^^^^^^^^^^^

The ``default`` preset configures the build in the ``build`` directory with the vcpkg toolchain.
The first configuration builds the dependencies from source, which takes a few minutes, and they
are installed into ``build/vcpkg_installed``:

.. code:: console

   $ cmake --preset=default -DCMAKE_BUILD_TYPE=Release
   $ cmake --build build

The result is the ``centroid_partition`` shared library, which contains the SIMD kernels. The
headers are in the ``include`` directory.

.. note::

   Ninja generates a build with a single configuration, so the build type is chosen when the
   project is configured, and the ``--config`` option of ``cmake --build`` has no effect. Without
   ``CMAKE_BUILD_TYPE`` the library is built without optimizations.

The settings, which are specific to your machine, belong to the ``CMakeUserPresets.json`` file. It
is ignored by git. For example, the following preset finds vcpkg in the home directory without the
``VCPKG_ROOT`` variable:

.. code:: json

   {
     "version": 2,
     "configurePresets": [
       {
         "name": "local",
         "inherits": "default",
         "environment": {"VCPKG_ROOT": "$env{HOME}/vcpkg"}
       }
     ]
   }

.. code:: console

   $ cmake --preset=local -DCMAKE_BUILD_TYPE=Release

The build is configured by the following options:

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Option
     - Default
     - Description
   * - ``CENTROID_PARTITION_BUILD_TESTS``
     - ``ON``
     - Build the C++ unit tests, they require Catch2.
   * - ``CENTROID_PARTITION_BUILD_PYTHON``
     - ``OFF``
     - Build the Python extension, the Python package build sets it.
   * - ``BUILD_SHARED_LIBS``
     - ``ON``
     - Build the shared library, ``OFF`` builds the static one.
.. note::

   On macOS the search of the nearest centroids of single-precision points multiplies the matrices
   with the `Accelerate <https://developer.apple.com/documentation/accelerate?language=objc>`_
   framework instead of the SIMD kernel. It is a part of the operating system, so the wheels
   bundle nothing, and it has no option to turn it off.

Running C++ tests
^^^^^^^^^^^^^^^^^

The unit tests are the Catch2 executables, which are registered in CTest:

.. code:: console

   $ ctest --test-dir build --output-on-failure

Installing C++ library
^^^^^^^^^^^^^^^^^^^^^^

To install the library, its headers and the CMake package files, run:

.. code:: console

   $ cmake --install build --prefix <prefix>

The installation consists of two components: ``cxx`` is the library with its headers and CMake
files, and ``python`` is the Python extension. Both are installed by default, and the
``--component`` option of ``cmake --install`` installs just one of them. The Python package build
installs the ``python`` component only.

A CMake project then finds the installed library, as long as it can find Highway and oneTBB too:

.. code:: cmake

   find_package(centroid_partition CONFIG REQUIRED)
   target_link_libraries(main PRIVATE centroid_partition::centroid_partition)

Building Python package
^^^^^^^^^^^^^^^^^^^^^^^

The Python package is built by `scikit-build-core <https://scikit-build-core.readthedocs.io>`__,
which runs CMake in an isolated environment. The build needs to find the dependencies installed by
vcpkg, so point it to the vcpkg toolchain:

.. code:: console

   $ export CMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake

To work on the package, install it in the editable mode together with the dependencies of the
tests. The command creates the ``.venv`` environment, builds the extension, which compiles the
dependencies on the first run, and installs the package. The Python sources are imported from the
``src`` directory, so a change in them does not need a rebuild:

.. code:: console

   $ uv sync --group test
   $ uv run python -c "import centroid_partition; print(centroid_partition.__version__)"

The extension is built once, so after a change of the C++ sources reinstall the package:

.. code:: console

   $ uv sync --group test --reinstall-package centroid-partition

The Python tests are in the ``test`` directory next to the C++ ones:

.. code:: console

   $ uv run pytest

.. note::

   ``uv sync`` removes the packages that are not dependencies of the project, so pass the
   ``--group test`` option every time, otherwise the dependencies of the tests are uninstalled.

To build a wheel, which is written into the ``dist`` directory, run:

.. code:: console

   $ uv build --wheel

On macOS set ``MACOSX_DEPLOYMENT_TARGET`` to the oldest version of the system the wheel should
support, otherwise the wheel is tagged with the version of the system it is built on.

Building documentation
^^^^^^^^^^^^^^^^^^^^^^

The documentation is built by `Sphinx <https://www.sphinx-doc.org>`__. The API reference of C++ is
generated from the comments of the headers by Doxygen, which is run by the Sphinx configuration, so
Doxygen needs to be installed:

.. code:: console

   $ uv run --with-requirements documentation/requirements.txt sphinx-build -b html documentation build/docs

The pages are written into ``build/docs``. The requirements of the documentation are installed
only for the command, so they do not interfere with the project environment. To rebuild the pages
on a change of the sources, and to serve them locally, run ``sphinx-autobuild`` the same way
instead of ``sphinx-build``.

Code style
^^^^^^^^^^

The code is checked by `pre-commit <https://pre-commit.com>`__ hooks: ``clang-format`` formats the
C++ code, ``ruff`` formats and lints the Python code, ``mypy`` checks the types, and ``codespell``
and ``cppcheck`` look for misspellings and for the mistakes in the C++ code. Install the hooks into
the repository to run them on every commit, or run them on all the files:

.. code:: console

   $ pre-commit install
   $ pre-commit run --all-files
