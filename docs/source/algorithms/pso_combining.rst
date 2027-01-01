.. _algorithms_pso_combining:

Combining variants
==================

.. todo:: Every method works with every other, and settings never change each other.

How to combine them
-------------------

.. todo:: One sentence.

.. code-block:: python

   gfo.pso(
       objective, lo, hi, d=10,
       learning=gfo.LearningSettings("comprehensive"),
       inertia=gfo.InertiaSettings("linear"),    # 0.9 to 0.4
   )

Combinations that work well
---------------------------

.. todo:: A table: combination, kind of problem, why.

Combinations to avoid
---------------------

.. todo:: If there are any.

Finding your own
----------------

.. todo:: How to compare combinations on a problem: several seeds and the same number of evaluations.

.. seealso::

   :ref:`algorithms_pso_inertia` · :ref:`algorithms_pso_learning` ·
   :ref:`algorithms_pso_multi_swarm` · A method that doesn't exist yet: :ref:`guide_variant`
