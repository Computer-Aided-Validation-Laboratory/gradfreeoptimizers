.. _install_all:

Installation
===================

.. include:: /_includes/pending.rst

If you have **Python 3.10 or newer** installed, you can set up ``gradfreeoptimizers``
using your preferred package manager.

.. tab-set::

   .. tab-item:: pip

      .. code-block:: bash

          # Create a virtual environment with a supported Python version
          python -m venv gfo-env

          # Activate the environment
          source gfo-env/bin/activate  # On Windows: .\gfo-env\Scripts\Activate.ps1

          # Install gradfreeoptimizers
          pip install gradfreeoptimizers

   .. tab-item:: uv

      .. code-block:: bash

          # Initialize a new project with a supported Python version
          uv init try-gfo
          cd try-gfo

          # Add gradfreeoptimizers as a dependency
          uv add gradfreeoptimizers


   .. tab-item:: conda

      .. code-block:: bash

          # Create a conda environment with Python 3.13
          conda create -n gfo-env python=3.13

          # Activate the environment
          conda activate gfo-env

          # Install gradfreeoptimizers
          pip install gradfreeoptimizers

**We have detailed install guides for non-specialist python users for the common operating systems below.
This includes walkthroughs on how to install the correct python version for your operating system and how to setup a virtual environment.**

.. toctree::
   :maxdepth: 1

   linux.rst
   macos.rst
   windows.rst
