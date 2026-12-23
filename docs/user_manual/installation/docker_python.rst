Docker Containers for ParFlow
=============================

Docker is a container technology that allows us to bundle the full software stack
into a virtual image of a Linux installation that can then be run into various
operating systems. In order to use Docker, you will need to have Docker installed
on your computer. For more information you can follow `this guide <https://docs.docker.com/get-docker/>`_.

The ``docker`` directory of the ParFlow repository captures the definition of various
Docker images that could be used for development, testing, and runtime.

These builds of ParFlow include Hypre, NetCDF, CLM, and Silo and Python 3
inside an Ubuntu system.

The **development** images contain the source along with the build tree of all the
required components. This typically allows the user to use them for doing
incremental builds and testing new code changes when their machines don't allow
them to build ParFlow.

The **runtime** image only provides the executables of the code, so simulations
can be run using those images without the extra weight of the build tree or
development tools required to compile the software.

To enable that directory in your build environment,
you will need to set ``PARFLOW_ENABLE_DOCKER=ON``.

.. rubric:: Building

We created convenient targets for you to use that will build those Docker images
for you. Depending on which CMake generator (**make/ninja**) you are using, you
should be able to run the following set of targets:

* **DockerBuildDevelopment**
* **DockerBuildRuntime**

.. rubric:: Testing

We also have helper targets to run the tests inside docker to see if everything
is working as expected.

* **DockerTestDevelopment**
* **DockerTestRuntime**

For the runtime testing, we just picked a simple test but you could run one on
your own with a command line similar to the one below:

.. code-block:: bash

   docker run --rm -v ~/Documents/code/Intern/parflow/test/python:/tests -it parflow-runtime /tests/base/van-genuchten-file/van-genuchten-file.py

.. rubric:: Running

Once the **runtime** image is built, you can run the Docker image with the following
command which will automatically execute python3, which means you can provide the
python script that you want to run as argument (assuming the path is valid inside
the container):

.. code-block:: bash

   docker run --rm -it parflow-runtime

For example, if you want to run a script that exists in your current directory, you
could run the following:

.. code-block:: bash

   docker run --rm -v $PWD:/run -it parflow-runtime /run/my_script.py

If you want to have a shell and just run python3 manually inside that container,
you can execute the following in the command line:

.. code-block:: bash

   docker run --rm --entrypoint /bin/bash -it parflow-runtime

.. rubric:: Running the Docker Container with Python Packages

This is a step-by-step guide for running ParFlow in a Docker container that includes Python packages (pftools and HydroFrame packages subsettools and hf_hydrodata).

1. Make sure you have the latest version of Docker Desktop. Go to `Docker <https://www.docker.com/products/docker-desktop/>`_ and download Docker Desktop. Make sure you download the correct version based on your computer’s operating system and architecture. Follow the instructions to install Docker Desktop.

.. image:: https://raw.githubusercontent.com/hydroframe/parflow_short_course_updated/main/Docker.png
   :alt: Screenshot

2. Launch Docker Desktop. The application should be running while you do the next steps. (You might need to create a Docker account and sign in if you don’t already have one.)

3. Start a new terminal session (outside Docker) to type the commands in the next two steps:

4. Pull the parflow/subsettools image from DockerHub. Choose the correct version based on your computer’s architecture.

**NOTE:** *If your Docker is running out of space, you might need to use `docker system prune <https://docs.docker.com/engine/reference/commandline/system_prune/>`_ with the appropriate options to clear out old containers and make space for the new one.*

* For the x86_64/amd64 (Intel Chip for Mac or Windows) architecture:

.. code-block:: bash

   docker pull george135/subsettools_amd64-june2025

* For the arm64 (M1/M2 chip for Mac) architecture:

.. code-block:: bash

   docker pull george135/subsettools_arm64-june2025

5. Once the image has finished downloading, you can run the container with:

* For the x86_64/amd64 architecture:

.. code-block:: bash

   docker run -dp 8888:8888 george135/subsettools_amd64-june2025:latest start-notebook.sh --NotebookApp.token=''

* For the arm64 architecture:

.. code-block:: bash

   docker run -dp 8888:8888 george135/subsettools_arm64-june2025:latest start-notebook.sh --NotebookApp.token=''

6. Use a browser to navigate to your `JupyterLab container <http://localhost:8888/lab?>`_ or use the link that will appear next to your container on the Docker Desktop application:

.. image:: https://raw.githubusercontent.com/hydroframe/parflow_short_course_updated/main/Docker2.png
   :alt: Screenshot

7. You should see a JupyterLab environment like this:

.. image:: https://raw.githubusercontent.com/hydroframe/parflow_short_course_updated/main/Docker3.png
   :alt: Screenshot

8. Click on the Terminal application to start a terminal session *inside* the container.

9. Clone the ParFlow short course GitHub repository:

.. code-block:: bash

   git clone https://github.com/hydroframe/parflow_short_course_updated.git

10. Navigate to the ``gridding`` folder and click on the ``box_domain_setup_full.ipynb`` notebook.

11. Make sure the notebook runs successfully without errors.

.. image:: https://raw.githubusercontent.com/hydroframe/parflow_short_course_updated/main/Docker4.png
   :alt: Screenshot

12. Congratulations, you're all setup!
