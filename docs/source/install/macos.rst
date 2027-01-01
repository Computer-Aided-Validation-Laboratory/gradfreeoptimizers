.. _install_mac:

MacOS
######

.. include:: /_includes/pending.rst

Configuring Python
******************

``gradfreeoptimizers`` supports Python 3.10 and newer.
Homebrew is a free and open-source commonly used package manager for macOS that often simplifies the process of installing, updating, and managing software.

Install via Homebrew
=====================
Simple installation instructions for Homebrew itself be found at `<https://brew.sh/>`_.

After you have homebrew setup, you can install python3.13 with:

.. code-block:: bash

    brew install python@3.13

To verify the installation you can try the command:

.. code-block:: bash

   which python3.13

Install via Python.org
======================

To install python3.13 from `<https://python.org>`_ hover over the “Downloads” link in the navigation. Select macOS.
You'll then need to select 3.13 (or whatever the latest version of 3.13 is).
This should download the installer which you can then run through.

If you have multiple python version the above instructions should put python in
location ``/Library/Frameworks/Python.framework/Versions/3.13/bin/``. In that
folder there should be a ``python3``, which is really a link to ``python3.13``.


Virtual Environment
********************

We recommend installing ``gradfreeoptimizers`` in a virtual environment using ``venv`` or ``gradfreeoptimizers`` can be installed into an existing environment of your choice.
To create a virtual environment for ``gradfreeoptimizers`` first open a terminal, navigate
to the folder in which to install it (using ``cd``), and use:

.. code-block:: batch

   python3.13 -m venv gfo-env

This will create a virtual environment called 'gfo-env' in a folder of the same name. To activate the virtual environment from your current location type this into your terminal:

.. code-block:: batch

   source gfo-env/bin/activate

If this has worked you should see '(gfo-env)' at the start of your command prompt line showing the environment is activated. If you ever need to activate the environment in a new command prompt you just need to run the 'activate' script again from the folder you are currently in.

Virtual Environments in VSCode
===============================

To use your virtual environment in VSCode to run some of the examples you will need to make sure you have selected your virtual environment as your python interpreter.
To do this first open the folder that you want to work from which should be the same folder that contains your virtual environment folder (that is the gfo-env folder).
Now go to the search bar at the top or open the command palette using cmd+shift+P and type 'Python: Select Interpreter'.
You should see your virtual environment listed which you can select. Now when you run python scripts VSCode should automatically use your virtual environment.

Installation from PyPI
***********************

``gradfreeoptimizers`` can be installed from PyPI. Ensure your virtual environment is activated (you should see '(gfo-env)' terminal) and run the following:

.. code-block:: batch

   pip install gradfreeoptimizers

You should now be able to start a Python interpreter in your terminal using
(again make sure your gfo-env is active):

.. code-block:: bash

   python

Now check that you can import gfo in the interpreter:

.. code-block:: python

   import gfo

If there are no errors then everything has worked and you can now move on to looking at some of our examples to get you started.


Installation from Source
***************************

This will only be needed if you want an editable installation of ``gradfreeoptimizers`` for most applications users will want to use the PyPI version above.

Dependencies
============

Apple has disabled OpenMP for the default C/C++ compilers shipped with Xcode.
Therefore, you need to install ``libomp`` using the homebrew (https://brew.sh/) package manager:

.. code-block:: bash

   brew install libomp

Clone and Install the Github Repository
=======================================

Clone ``gradfreeoptimizers`` to your local system using git:

.. code-block:: bash

   git clone https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers.git

For this case it is normally easier to keep your virtual environment stored in the ``gradfreeoptimizers`` folder so create a virtual environment there first. Then, ensure your virtual environment is activated and run the following command from the ``gradfreeoptimizers`` folder:

.. code-block:: bash

   pip install -e .

This will create an editable/developer installation of ``gradfreeoptimizers``.
Now check that you can import gfo in the interpreter:

.. code-block:: python

   import gfo

If there are no errors then everything has worked and you can now move on to looking at some of our examples to get you started.
