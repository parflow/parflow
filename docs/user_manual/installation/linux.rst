Linux Install Guide
===================

Ubuntu 22.04 LTS and 24.04 LTS.

.. note::

   This guide mirrors the build sequence used by the ParFlow continuous
   integration (CI) tests on Linux, defined in
   ``.github/workflows/linux.yml`` (the ``Ubuntu 22.04 GCC`` and
   ``Ubuntu 24.04 GCC`` configurations). Because those steps are exercised on
   every commit, the instructions below are known to work. If the CI
   configuration changes (supported Ubuntu versions, package names, dependency
   versions or CMake flags), **this guide must be updated to match**.

.. Maintainers: keep this file in sync with .github/workflows/linux.yml.
   linux.yml contains a matching note pointing back to this file.

Overview
--------

This guide covers the installation of ParFlow and its required supporting software on Ubuntu 22.04 LTS or 24.04 LTS using the GCC compilers and OpenMPI. We assume a basic level of computational knowledge (i.e. the command line). The steps we'll be following are:

1. Install the required system packages
2. Set up the environment
3. Install Silo library
4. Install Hypre library
5. (Optional) Install NetCDF
6. Install and test ParFlow

Commands entered at the command line are prefaced with a '> ' and everything after can be copied and pasted. Sometimes double hyphens and quotes don't copy/paste well so you may need to go back and correct those. *Note that you must have admin privileges on your system because we need to use "sudo" to install some packages.*

Other Ubuntu releases and other Linux distributions are not part of the ParFlow test matrix. They will probably work if the equivalent packages are installed, but they are not tested.

1.0 - System packages
---------------------

Ubuntu doesn't ship with all of the programs and libraries needed to build ParFlow, so we install those first. This installs the C/C++/Fortran compilers, CMake, the TCL development files, and the parallel HDF5 libraries (which also pull in OpenMPI):

.. code-block:: none

   > sudo apt-get update
   > sudo apt-get install curl wget git cmake build-essential tcl-dev tk-dev gfortran hdf5-helpers libcurl4 libcurl4-gnutls-dev

The name of the parallel HDF5 runtime package depends on the Ubuntu version.

On Ubuntu 22.04:

.. code-block:: none

   > sudo apt-get install libhdf5-openmpi-103 libhdf5-openmpi-dev

On Ubuntu 24.04:

.. code-block:: none

   > sudo apt-get install libhdf5-openmpi-103-1t64 libhdf5-openmpi-dev

To use the ParFlow Python tools (``pftools``), also install Python:

.. code-block:: none

   > sudo apt-get install python3 python3-venv

The CMake version provided by Ubuntu 22.04 (3.22) and later is sufficient to build ParFlow, so there is no need to build CMake from source. Verify that the compilers and MPI wrappers are working with

.. code-block:: none

   > gfortran --version
   > cmake --version
   > mpicc --version
   > mpirun --version

If anything goes wrong you'll need to troubleshoot and get that resolved before moving on, but Ubuntu is usually pretty good about installing those for us.

2.0 - Setting up the environment
--------------------------------

We'll install ParFlow and its dependencies into two directories in your home folder, and use a few environment variables to refer to them. Define them in your current shell with

.. code-block:: none

   > export PARFLOW_DIR=$HOME/install
   > export PARFLOW_DEP_DIR=$HOME/depend
   > export LD_LIBRARY_PATH=$PARFLOW_DEP_DIR/lib64:$PARFLOW_DEP_DIR/lib:$LD_LIBRARY_PATH
   > export PATH=$PARFLOW_DEP_DIR/bin:$PARFLOW_DIR/bin:$PATH
   > mkdir -p $PARFLOW_DIR $PARFLOW_DEP_DIR/include $PARFLOW_DEP_DIR/lib

To make these definitions permanent, add the four ``export`` lines to the *bottom* of your ``.bashrc`` and run ``source ~/.bashrc``. If you choose different directory names, update the definitions accordingly.

Next, create a working directory to hold the source code and downloads for the dependencies:

.. code-block:: none

   > mkdir -p ~/PFTree
   > cd ~/PFTree

3.0 - Installing the Silo library
---------------------------------

The following downloads, builds and installs Silo 4.12.0 into ``$PARFLOW_DEP_DIR``:

.. code-block:: none

   > cd ~/PFTree
   > mkdir silo
   > cd silo
   > curl -L https://github.com/LLNL/Silo/archive/refs/tags/4.12.0.tar.gz | tar --strip-components=1 -xz
   > ./configure --disable-silex --disable-hzip --disable-fpzip --enable-shared=yes --prefix=$PARFLOW_DEP_DIR
   > make -j 2 install

4.0 - Installing the Hypre library
----------------------------------

Hypre is a library of solvers that ParFlow uses. The following downloads, builds and installs Hypre 2.33.0 into ``$PARFLOW_DEP_DIR`` using the MPI compiler wrappers:

.. code-block:: none

   > cd ~/PFTree
   > wget https://github.com/hypre-space/hypre/archive/v2.33.0.tar.gz
   > tar xf v2.33.0.tar.gz
   > cd hypre-2.33.0
   > cmake -S src -B build -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_INSTALL_PREFIX=$PARFLOW_DEP_DIR -DHYPRE_ENABLE_MPI=ON
   > cmake --build build --parallel 4
   > cmake --install build

5.0 - Installing NetCDF (optional)
----------------------------------

NetCDF is only needed if you want ParFlow to be able to write NetCDF output. The NetCDF package provided by Ubuntu is missing features needed by the ParFlow writers, so NetCDF-C and NetCDF-Fortran are built from source against the parallel HDF5 libraries installed in step 1. Skip this section if you do not need NetCDF output.

.. code-block:: none

   > cd ~/PFTree
   > mkdir netcdf-c
   > cd netcdf-c
   > curl -L https://github.com/Unidata/netcdf-c/archive/v4.9.0.tar.gz | tar --strip-components=1 -xz
   > CC=mpicc CPPFLAGS=-I/usr/include/hdf5/openmpi LDFLAGS=-L/usr/lib/x86_64-linux-gnu/hdf5/openmpi ./configure --prefix=$PARFLOW_DEP_DIR
   > make
   > make install
   > cd ~/PFTree
   > mkdir netcdf-fortran
   > cd netcdf-fortran
   > curl -L https://github.com/Unidata/netcdf-fortran/archive/v4.5.4.tar.gz | tar --strip-components=1 -xz
   > CC=mpicc FC=mpifort CPPFLAGS=-I$PARFLOW_DEP_DIR/include LDFLAGS=-L$PARFLOW_DEP_DIR/lib ./configure --prefix=$PARFLOW_DEP_DIR
   > make
   > make install

6.0 - Installing and testing ParFlow
------------------------------------

Installing with CMake
~~~~~~~~~~~~~~~~~~~~~

CMake uses a separate build folder to "configure" everything, which is then copied to the "install" path after it all checks out. First set the MPI compiler wrappers as the compilers and clone the ParFlow repository:

.. code-block:: none

   > export CC=mpicc CXX=mpicxx F77=mpif77 FC=mpif90
   > cd ~/PFTree
   > git clone https://github.com/parflow/parflow.git --branch master --single-branch

Then configure, build and install ParFlow:

.. code-block:: none

   > cd ~/PFTree
   > cmake -S parflow -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PARFLOW_DIR -DPARFLOW_AMPS_LAYER=mpi1 -DPARFLOW_AMPS_SEQUENTIAL_IO=true -DPARFLOW_ENABLE_TIMING=TRUE -DPARFLOW_HAVE_CLM=ON -DHYPRE_ROOT=$PARFLOW_DEP_DIR -DSILO_ROOT=$PARFLOW_DEP_DIR -DPARFLOW_ENABLE_PYTHON=ON -DPARFLOW_ENABLE_TCL=ON -DMPIEXEC_POSTFLAGS='--oversubscribe'
   > cd build
   > make -j 2 install

*Note: The cmake command above is really long so be sure to scroll over and copy the whole thing if you're using a copy/paste driven strategy.*

The flags above match the default ParFlow configuration used in the CI tests. Adjust them as needed:

- If you did not install Python in step 1, use ``-DPARFLOW_ENABLE_PYTHON=OFF``.
- TCL support (``-DPARFLOW_ENABLE_TCL``) is being deprecated; use ``OFF`` if you don't need it.
- If you installed NetCDF in step 5, append ``-DNETCDF_DIR=$PARFLOW_DEP_DIR -DNETCDF_Fortran_ROOT=$PARFLOW_DEP_DIR -DPARFLOW_ENABLE_HDF5=TRUE`` to the ``cmake`` command.

Testing
~~~~~~~

Lastly, test ParFlow with the built-in test suite:

.. code-block:: none

   > export OMPI_MCA_rmaps_base_oversubscribe=1
   > export OMP_NUM_THREADS=1
   > cd ~/PFTree/build
   > ctest --output-on-failure

The ``OMPI_MCA_rmaps_base_oversubscribe`` setting and the ``--oversubscribe`` CMake flag allow OpenMPI to run tests that need more processes than your machine has cores. Without them, tests that require a processor topology larger than your hardware (for example, 8 processes on a 6 core machine) will fail. If those tests pass, you should be all set.

Optional cleanup
~~~~~~~~~~~~~~~~

Since ParFlow is now installed in ``$PARFLOW_DIR``, the temporary build folder is no longer necessary and can be removed if you'd like. It's not really necessary to do this (definitely leave it if you plan on updating your ParFlow build). The downloaded dependency sources in ``~/PFTree`` can be removed in the same way.

.. code-block:: none

   > rm -rf ~/PFTree/build
