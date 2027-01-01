.. _install_linux:

Ubuntu Linux
############

.. include:: /_includes/pending.rst

Configuring Python
------------------

``gradfreeoptimizers`` supports Python 3.10 and newer.
To install a specific Python version without changing your operating system
Python, first add the deadsnakes repository to apt:

.. code-block:: bash

   sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt update

For example, install Python 3.13:

.. code-block:: bash

   sudo apt install python3.13 python3.13-dev python3.13-venv

Check the selected Python installation using the following command:

.. code-block:: bash

   python3.13

If everything has worked you should see an interactive Python console. You can now exit it using ``quit()``.

Virtual Environment
------------------------

We recommend installing ``gradfreeoptimizers`` in a virtual environment using ``venv`` or ``gradfreeoptimizers`` can be installed into an existing environment of your choice. To create a specific virtual environment for ``gradfreeoptimizers`` navigate to the directory you want to install the environment and use:

.. code-block:: bash

   python3.13 -m venv gfo-env

Now activate the virtual environment:

.. code-block:: bash

   source gfo-env/bin/activate

If you need to activate the environment again in a new terminal use the above command from the directory containing the 'gfo-env' directory.

Installation from PyPI
------------------------
``gradfreeoptimizers`` can be installed from PyPI. Ensure your virtual environment is activated (you should see '(gfo-env)' in your terminal) and run the following:

.. code-block:: bash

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
------------------------


When installing from source you'll need a C++ compiler (GCC 11 or newer). It's likely that
you'll already have one. If not, you can install it using the ``apt`` package
manager with:

.. code-block:: bash

   sudo apt update
   sudo apt install gcc g++

Once done, you can clone ``gradfreeoptimizers`` to your local system using:

.. code-block:: bash

   git clone https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers.git

``cd`` to the root directory of ``gradfreeoptimizers``. Ensure your virtual environment is activated and run the following command from the ``gradfreeoptimizers`` directory:

.. code-block:: bash

   pip install -e .

This will create an editable/developer installation of ``gradfreeoptimizers``. Now check that you can import gfo in the interpreter:

.. code-block:: python

   import gfo

If there are no errors then everything has worked and you can now move on to looking at some of our examples to get you started.
