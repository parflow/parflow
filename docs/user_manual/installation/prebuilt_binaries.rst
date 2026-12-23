Installing ParFlow from Pre-built Binaries (Linux and MacOS)
============================================================

Instructions for setting up ParFlow locally with pre-built MacOS and Linux binaries
-----------------------------------------------------------------------------------

Please note that this feature is under development. Future ParFlow releases with include pre-built binaries as part of the release. More information will be provided in the `ParFlow Google Group <https://groups.google.com/g/parflow?pli=1>`_.

MacOS
~~~~~

This archive contains a self-contained ParFlow installation for Apple-Silicon Macs (arm64). All required shared libraries (MPI, HDF5, NetCDF, HYPRE, TCL, etc.) are bundled — no Homebrew or other package manager is needed to run ParFlow itself.

What is included
^^^^^^^^^^^^^^^^

.. code-block:: text

   install/
     bin/           ParFlow executables, MPI launchers, helper scripts
     lib/           ParFlow libraries and all bundled shared dependencies
     lib/openmpi/   OpenMPI MCA plugin modules
     config/        CMake/build metadata (including pf-cmake-env.sh)
     share/openmpi/ OpenMPI help text and runtime data
     etc/           OpenMPI configuration files

Supported platform
^^^^^^^^^^^^^^^^^^

- **Architecture:** Apple Silicon (arm64)
- **Minimum macOS:** 15 (Sequoia) — the version used by the CI build
  runner. Newer versions should work; older versions may or may not.

Installation
^^^^^^^^^^^^

1. Download the pre-built binaries from the `MacOS artifact <https://github.com/parflow/parflow/actions/runs/26672439563/artifacts/7304739867>`_.

2. Navigate to your ``Downloads`` folder, and double-click on the zip archive ``parflow-macos-arm64.zip``. The resulting ``install`` directory is where ParFlow will be located on your system.

3. Open your terminal, and run the following command from the ``Downloads`` directory:

.. code-block:: bash

   xattr -dr com.apple.quarantine install/

The `xattr` step above is required because the binaries are not
Apple-notarized. If you skip it, macOS may block execution or silently
kill processes.

4. Set the ``PARFLOW_DIR`` environment variable to your install location. For example, in a Python script, add the line

.. code-block:: python

   os.environ['PARFLOW_DIR'] = '/Users/<your_username>/Downloads/install'

or in a shell script, add the line

.. code-block:: bash

   export PARFLOW_DIR=/Users/<your_username>/Downloads/install

The PARFLOW_DIR environment variable must be set and point to the extracted install/ directory. Both the ParFlow run script and the bundled OpenMPI runtime depend on it to locate configuration files and support data at runtime.

5. Note that in addition to these pre-built binaries, you will also need a Python environment containing ``pftools``. This package can be installed with

.. code-block:: bash

   pip install pftools

Linux
~~~~~

This archive contains a self-contained ParFlow installation for Linux x86_64 built on the project's self-hosted HPC runner using cluster modules for OpenMPI, HDF5, and NetCDF. HYPRE is built in CI; all runtime libraries are bundled under a single install prefix — no separate deps/ tree and no system MPI/HDF5 packages required to run ParFlow.

What is included
^^^^^^^^^^^^^^^^

.. code-block:: text

   release-install/
     bin/           parflow, mpiexec, mpirun, helper scripts
     lib/           ParFlow and bundled shared libraries
     libexec/       OpenMPI ORTE helpers (e.g. orted for singleton MPI_Init)
     config/        pf-cmake-env.sh (relocatable MPI paths)
     share/         OpenMPI / PRTE / PMIx runtime data
     etc/           OpenMPI configuration
     parflow-env.sh Environment setup script

Supported platform
^^^^^^^^^^^^^^^^^^

- **Architecture:** x86_64
- **GPU:** CPU / MPI1 only (no CUDA/Kokkos in this workflow).

Installation
^^^^^^^^^^^^

1. Download the pre-built binaries from the `Linux artifact <https://github.com/parflow/parflow/actions/runs/26650477704/artifacts/7297049803>`_. You will get a file like ``parflow-pr-742-7f54d79e4655c3dd2abdfd5bb12759cfa43a3adb-linux-x86_64.tar.gz.zip``
2. Run the following commands:

.. code-block:: bash

   unzip parflow-<tag>-linux-x86_64.tar.gz
   tar -xvf parflow-<tag>-linux-x86_64.tar.gz

You will end up with a directory called ``release-install``. This is where your local ParFlow installation will be located.

3. Set the ``PARFLOW_DIR`` environment variable to your install location. For example, in a Python script, add the line

.. code-block:: python

   os.environ['PARFLOW_DIR'] = '/path/to/release-install'

or in a shell script, add the line

.. code-block:: bash

   export PARFLOW_DIR=/path/to/release-install

Alternatively, you can source the ``parflow-env.sh`` script. This will set the PARFLOW_DIR variable in your shell.

.. code-block:: bash

   source parflow-env.sh 

The PARFLOW_DIR environment variable must be set and point to the extracted install/ directory. Both the ParFlow run script and the bundled OpenMPI runtime depend on it to locate configuration files and support data at runtime.

4. Note that in addition to these pre-built binaries, you will also need a Python environment containing ``pftools``. This package can be installed with

.. code-block:: bash

   pip install pftools
