.. _guide_objective:

Writing your own objective function
===================================

.. todo:: What an objective is, and what gfo expects from it.

Many points per call
--------------------

.. todo:: The default: points of shape ``(n, d)`` in, ``n`` values out. With an example.

One point per call
------------------

.. todo:: ``vectorized=False``: when it is useful, and what it costs.

Bounds and dimensions
---------------------

.. todo:: One bound for all dimensions or one per dimension, and parameters with different units.

Objectives that need data
-------------------------

.. todo:: How to give an objective measurements, a model or settings.

Maximizing
----------

.. todo:: Negate the objective.

Evaluations that fail
---------------------

.. todo:: What happens with NaN and inf.

Objectives in C++
-----------------

.. todo:: Using the engine from C++, with a link to :ref:`examples_cpp`.

.. seealso::

   :doc:`/examples/pso/02_your_own_objective` · :func:`gfo.pso` · :ref:`api_problems`
