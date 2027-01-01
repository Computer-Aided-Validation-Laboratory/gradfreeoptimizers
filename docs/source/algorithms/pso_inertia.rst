.. _algorithms_pso_inertia:

Inertia settings
================

.. todo:: What the inertia weight changes in a run.

How to use it
-------------

.. todo:: One sentence.

.. code-block:: python

   inertia_settings = gfo.InertiaSettings("linear", w_start=0.9, w_end=0.4)
   result = gfo.pso(objective, lo, hi, d=10, inertia=inertia_settings)

   result.inertia_history    # The inertia weight of every iteration.

Which one to use
----------------

.. todo:: Advice per kind of problem. Source: ``src/pso/inertia/README.md``, section 1.

Fixed curves
^^^^^^^^^^^^

.. todo:: When to choose one of them.

Random weights
^^^^^^^^^^^^^^

.. todo:: When to choose one of them.

Weights that react to the swarm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. todo:: When to choose one of them, and the warning about adding a constant to the objective.

.. seealso::

   Theory: :ref:`theory_pso_inertia` · API: :class:`gfo.InertiaSettings`
