.. _api_pso:

Optimizer and result
====================

.. currentmodule:: gfo

.. autosummary::
   :toctree: generated
   :nosignatures:

   pso

Result
------

.. todo::

   Most attributes below have no description yet. It has to be added in
   ``src/pso/pso_bindings.cpp``. Until then :func:`gfo.pso` describes the result.

.. autoclass:: PSOResult
   :members:
   :undoc-members:

.. autoclass:: PSODiagnostics
   :members:
   :undoc-members:

Settings of the C++ engine
--------------------------

.. autoclass:: PSOSettings
   :members:
   :undoc-members:

Properties of the build
-----------------------

.. py:data:: OPENMP
   :type: bool

   Whether the extension was built with OpenMP.

.. py:data:: MAX_THREADS
   :type: int

   The number of threads it can use.
