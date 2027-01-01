.. _install_windows:

Windows 11
==========

.. include:: /_includes/pending.rst

Installing python
-----------------

``gradfreeoptimizers`` supports Python 3.10 and newer. Install a supported
Python release for your system from https://www.python.org/downloads/.

Launch the installer, select 'custom installation' and make sure the 'py launcher' option is checked. Then click next and finish the installation. If you are prompted to disable the maximum path length then click this to confirm you want to disable the path length.

Starting Python with the py Launcher
-------------------------------------

To confirm your installation has worked, open a Windows command line using
'windows-key+r' and then type 'cmd'. From here enter the following to start an
interactive Python interpreter:

.. code-block:: batch

   py -3.11

If you see a Python prompt with ``>>>`` then everything has worked. If you
install other Python versions on Windows, start them with ``py -#.#``.

Troubleshooting the py launcher
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you have trouble starting the py launcher it is most likely because the py launcher is not on the user path. You can fix this with the following steps:

- Open the start menu by clicking on the windows icon, next to the power button click the settings icon which is a gear.
- In the search bar for settings in the top right corner type 'View Advanced System Settings', click on this option to open a window with tabs.
- Go to the 'Advanced' tab and at the bottom click the 'Environment Variables' button.
- In the 'User Variables' box at the top go to the 'PATH' and click edit.
- Add the path to the py launcher by clicking 'new'. The path will likely be: C:\\Users\\YOURUSERNAME\\AppData\\Local\\Programs\\Python\\Launcher\\, replacing YOURUSERNAME with your windows username.

You should now restart your system and try opening a python interpreter through the windows command line again.

Virtual Environment
------------------------

We recommend installing ``gradfreeoptimizers`` in a virtual environment using ``venv`` or ``gradfreeoptimizers`` can be installed into an existing environment of your choice. To create a specific virtual environment for ``gradfreeoptimizers`` first open a windows command prompt ('windows-key+r', type 'cmd', enter). Then navigate to the folder you want to install the environment in (using cd) and use:

.. code-block:: batch

   py -3.11 -m venv gfo-env

This will create a virtual environment called 'gfo-env' in a folder of the same name. To activate the virtual environment from your current location type this into the command prompt:

.. code-block:: batch

   gfo-env\Scripts\activate

If this has worked you should see '(gfo-env)' at the start of your command prompt line showing the environment is activated. If you ever need to activate the environment in a new command prompt you just need to run the 'activate' script again from the folder you are currently in.


Installation from PyPI
------------------------
``gradfreeoptimizers`` can be installed from PyPI. Ensure your virtual environment is activated (you should see '(gfo-env)' in your command prompt) and run the following:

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

Virtual Environments in VSCode
------------------------------

To use your virtual environment in VSCode to run some of the examples you will need to make sure you have selected your virtual environment as your python interpreter. To do this first open the folder that you want to work from which should be the same folder that contains your virtual environment folder (that is the gfo-env folder). Now go to the search bar at the top or open the command palette using ctrl+shift+p and type 'Python: Select Interpreter'. You should see your virtual environment listed which you can select. Now when you run python scripts VSCode should automatically use your virtual environment.

Installation from Source
------------------------
This will only be needed if you want an editable installation of ``gradfreeoptimizers`` for most applications users will want to use the PyPI version above.

Clone ``gradfreeoptimizers`` to your local system using git:

.. code-block:: bash

   git clone https://github.com/Computer-Aided-Validation-Laboratory/gradfreeoptimizers.git

For this case it is normally easier to keep your virtual environment stored in the ``gradfreeoptimizers`` folder so create a virtual environment there first.

You also need g++ from `MSYS2 <https://www.msys2.org/>`_ (ucrt64). OpenMP is a separate package there, so install both:

.. code-block:: bash

   pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-libgomp

On Windows, pip would choose Visual Studio. Select g++ before ``pip install`` (PowerShell):

.. code-block:: powershell

   $env:Path = "C:\msys64\ucrt64\bin;$env:Path"
   $env:CXX = "g++"
   $env:CMAKE_GENERATOR = "Ninja"

Then, ensure your virtual environment is activated and run the following command from the ``gradfreeoptimizers`` folder:

.. code-block:: bash

   pip install -e .

This will create an editable/developer installation of ``gradfreeoptimizers``.
