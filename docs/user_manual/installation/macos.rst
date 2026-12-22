MacOS Install Guide
===================

MacOS 26.7 (Tahoe) — Apple or Intel chip. Originally by Nick Engdahl (nick.engdahl@wsu.edu).

.. note::

   This guide follows the same recipe (compilers, libraries, and package versions) used by the ParFlow MacOS continuous integration workflow, ``.github/workflows/macos.yml``, which builds and tests ParFlow on ``macos-15``. If you run into problems, that file is the authoritative reference.

Overview
--------

Here we're going to briefly walk through the steps needed to install ParFlow on MacOS. We'll be assuming some basic level of computational knowledge and familiarity with the command line in the interest of brevity. The steps we'll be following are:

1. Install Homebrew and the command line tools
2. Install the compilers, CMake, OpenMPI, HDF5, TCL, and Python
3. Define the environment variables used during the build
4. Install the NetCDF libraries
5. Install the Silo library
6. Install the Hypre library
7. Install and test ParFlow

Commands to be entered at the command line are shown in code blocks and can be copied and pasted. Sometimes double hyphens and quotes don't copy/paste well so you may need to go back and correct those.

1.0 - Setting up Homebrew and the compilers
-------------------------------------------

Enable command line tools
~~~~~~~~~~~~~~~~~~~~~~~~~

The first thing we need to do is install the necessary components so we can build programs, which aren't setup in MacOS by default. Open a terminal window and type the following

.. code-block:: none

   xcode-select --install

(or ``sudo xcode-select --install`` if necessary). Verify that the default compilers are working with

.. code-block:: none

   clang -v
   Apple clang version 12.0.0 (clang-1200.0.32.27)
   Target: x86_64-apple-darwin20.1.0
   Thread model: posix
   InstalledDir: /Library/Developer/CommandLineTools/usr/bin

If you see that, you're on your way (though your version may be different).

Install Homebrew
~~~~~~~~~~~~~~~~

We'll use `Homebrew <https://brew.sh>`_ to install most of the prerequisites. If you don't already have it, follow the instructions on the Homebrew website, and make sure that ``brew`` is available in your shell (the installer prints the commands needed to add it to your ``PATH``). Then verify

.. code-block:: none

   brew --version

Install the compilers, CMake, MPI, HDF5, TCL, and Python
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CI workflow builds ParFlow with GCC and gfortran (rather than Apple's ``clang``) together with OpenMPI, parallel HDF5, and TCL 8. Install all of them with

.. code-block:: none

   brew install gcc cmake open-mpi hdf5-mpi tcl-tk@8 python@3.13 rust

The ``gcc`` package provides ``gfortran``. Note that ParFlow requires TCL 8.x (``tcl-tk@8``), not the newer TCL 9 that is the default ``tcl-tk`` formula. Homebrew keeps ``tcl-tk@8`` "keg-only", so we need to link it so that CMake can find it

.. code-block:: none

   brew link tcl-tk@8

Python 3.13 is used by the CI workflow rather than more recent versions because the Numba library does not yet work with later versions. Python is only needed if you want to build the ParFlow Python module (see below).

Verify that the MPI wrappers and Fortran compiler work

.. code-block:: none

   mpicc -v
   mpifort --version
   ompi_info | head

Note: make sure you are using the Homebrew gcc compilers with

.. code-block:: none

   export OMPI_CC=gcc-16 OMPI_CXX=g++-16 OMPI_FC=gfortran

Replace the 16 with your installed version of Homebrew:

.. code-block:: none

   ls $(brew --prefix)/bin | grep '^g++-'

2.0 - Defining necessary/helpful environment variables
------------------------------------------------------

We're going to put everything we build into a single folder so we're not cluttering the system. We'll define a few environment variables. Environment variables may be in a different place depending on the shell you're using but the default is z-shell, which is what we'll assume you're using. In your text editor of choice (vim, for example), add the following variables to your ``.zshrc`` configuration file, which lives in your home folder (i.e. ``cd ~``):

.. code-block:: none

   export HOMEBREW_PREFIX=$(brew --prefix)
   export PARFLOW_DEP_DIR=~/PFTree/depend
   export PARFLOW_DIR=~/PFTree/install
   export PATH=$PARFLOW_DEP_DIR/bin:$PATH
   export LD_LIBRARY_PATH=$PARFLOW_DEP_DIR/lib64:$PARFLOW_DEP_DIR/lib:$LD_LIBRARY_PATH

``PARFLOW_DEP_DIR`` is where the dependencies that we build from source (NetCDF, Silo, Hypre) get installed and ``PARFLOW_DIR`` is where ParFlow itself gets installed. Next source the file so the changes take effect and create the folders

.. code-block:: none

   source ~/.zshrc
   mkdir -p $PARFLOW_DEP_DIR/include $PARFLOW_DEP_DIR/lib $PARFLOW_DIR
   cd ~/PFTree

You can verify that the variables are defined using echo, for example ``echo $PARFLOW_DEP_DIR``.

3.0 - Installing the NetCDF libraries
-------------------------------------

The NetCDF package available from Homebrew is missing features needed by the ParFlow NetCDF writer, so we build NetCDF from source against the parallel HDF5 installed above. NetCDF-C comes first

.. code-block:: none

   cd ~/PFTree
   mkdir netcdf-c
   cd netcdf-c
   curl -L https://github.com/Unidata/netcdf-c/archive/v4.10.0.tar.gz | tar --strip-components=1 -xz
   CC=mpicc CPPFLAGS=-I$HOMEBREW_PREFIX/include LDFLAGS=-L$HOMEBREW_PREFIX/lib ./configure --prefix=$PARFLOW_DEP_DIR
   make -j 3
   make install

followed by NetCDF-Fortran

.. code-block:: none

   cd ~/PFTree
   mkdir netcdf-fortran
   cd netcdf-fortran
   curl -L https://github.com/Unidata/netcdf-fortran/archive/v4.6.1.tar.gz | tar --strip-components=1 -xz
   CC=mpicc FC=mpifort CPPFLAGS=-I$PARFLOW_DEP_DIR/include LDFLAGS=-L$PARFLOW_DEP_DIR/lib ./configure --prefix=$PARFLOW_DEP_DIR
   make -j 3
   make install

4.0 - Installing the Silo library
---------------------------------

Silo version 4.12.0 is available from GitHub. The following commands download, build, and install it

.. code-block:: none

   cd ~/PFTree
   mkdir silo
   cd silo
   curl -L https://github.com/LLNL/Silo/archive/refs/tags/4.12.0.tar.gz | tar --strip-components=1 -xz
   ./configure --disable-silex --disable-hzip --disable-fpzip --enable-shared=yes --disable-fortran --with-readline=no --prefix=$PARFLOW_DEP_DIR
   make -j 3 install

5.0 - Installing the Hypre library
----------------------------------

Hypre version 2.33.0 is also available from GitHub. It must be built with the MPI compiler wrappers so that it is linked to the same OpenMPI used by ParFlow

.. code-block:: none

   cd ~/PFTree
   mkdir hypre
   cd hypre
   curl -L https://github.com/hypre-space/hypre/archive/v2.33.0.tar.gz | tar --strip-components=1 -xz
   cd src
   CC=mpicc CXX=mpic++ FC=mpif77 F77=mpif90 ./configure --prefix=$PARFLOW_DEP_DIR
   make -j 3 install

6.0 - Installing and testing ParFlow
------------------------------------

Installing with CMake
~~~~~~~~~~~~~~~~~~~~~

CMake uses a separate build folder to "configure" everything, which is then copied to the "install" path after it all checks out. First, get the ParFlow source

.. code-block:: none

   cd ~/PFTree
   git clone https://github.com/parflow/parflow.git --branch master --single-branch
   cd parflow

Next, configure ParFlow. This is the same configuration used by the CI workflow (including NetCDF and the Python module, with CLM, timing, and sequential I/O enabled and the ``mpi1`` AMPS layer).

.. code-block:: none

   CC=mpicc CXX=mpicxx F77=mpif77 FC=mpif90 cmake -Bbuild -DCMAKE_BUILD_TYPE=Release -DPARFLOW_ENABLE_TIMING=TRUE -DPARFLOW_AMPS_LAYER=mpi1 -DPARFLOW_AMPS_SEQUENTIAL_IO=true -DPARFLOW_HAVE_CLM=ON -DHYPRE_ROOT=$PARFLOW_DEP_DIR -DSILO_ROOT=$PARFLOW_DEP_DIR -DNETCDF_DIR=$PARFLOW_DEP_DIR -DPARFLOW_ENABLE_HDF5=TRUE -DPARFLOW_ENABLE_PYTHON=TRUE -DPython3_EXECUTABLE=$(brew --prefix python@3.13)/bin/python3.13 -DCMAKE_INSTALL_PREFIX=$PARFLOW_DIR -DTCL_INCLUDE_PATH=$HOMEBREW_PREFIX/include -DTCL_LIBRARY=$HOMEBREW_PREFIX/lib/libtcl8.6.dylib -DTCL_TCLSH=$HOMEBREW_PREFIX/bin/tclsh8.6

Some notes on those options:

* The ``CC``, ``CXX``, ``F77``, and ``FC`` settings make sure that ParFlow is built with the OpenMPI compiler wrappers.
* The ``TCL_*`` options point CMake at the TCL 8.6 installation we linked with Homebrew earlier, since CMake would otherwise have trouble locating it.
* ``Python3_EXECUTABLE`` should point at the Python 3.13 installation you want to use (check with ``python3 --version``). If you don't need the Python module, set ``-DPARFLOW_ENABLE_PYTHON=FALSE`` and drop the ``Python3_EXECUTABLE`` option.
* If you don't need NetCDF output you can omit ``-DNETCDF_DIR`` and ``-DPARFLOW_ENABLE_HDF5``, in which case step 3.0 can be skipped as well.

Then build and install

.. code-block:: none

   cd build
   make -j 3 install

Testing ParFlow
~~~~~~~~~~~~~~~

Now, we're going to test ParFlow as the final step in the installation process. To do so, we'll use CTest from within the build folder

.. code-block:: none

   cd ~/PFTree/parflow/build
   make test

If the tests pass, you should be all set. Some tests need more MPI processes than your machine has cores (for example, 8 processes on a 6 core machine). If you see failures of that sort, tell OpenMPI to allow oversubscription and run the tests again

.. code-block:: none

   export OMPI_MCA_rmaps_base_oversubscribe=1
   make test

Without that setting, you may see something like this at the bottom of the test output:

.. code-block:: none

   97% tests passed, 7 tests failed out of 212

   Total Test time (real) = 326.45 sec

   The following tests FAILED:
   	100 - default_single.tcl_3_3_3 (Failed)
   	108 - default_richards.tcl_3_3_3 (Failed)
   	151 - clm.tcl_3_3_1 (Failed)
   	157 - clm.jac.tcl_3_3_1 (Failed)
   	163 - clm_forc_veg.tcl_3_3_1 (Failed)
   	169 - clm_varDZ.tcl_3_3_1 (Failed)
   	175 - clm_slope.tcl_3_3_1 (Failed)
   Errors while running CTest

Optional cleanup
~~~~~~~~~~~~~~~~

Since ParFlow is now installed in the location identified by your ``$PARFLOW_DIR`` the temporary build folder we made is no longer necessary and can be removed if you'd like. To do so

.. code-block:: none

   cd ~/PFTree/parflow
   rm -rf build

and it is no more, though it's not really necessary to do this.
