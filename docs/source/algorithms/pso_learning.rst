.. _algorithms_pso_learning:

Learning strategies
===================

.. todo:: What a learning strategy changes in a run.

How to use it
-------------

.. todo:: One sentence.

.. code-block:: python

   learning_settings = gfo.LearningSettings("comprehensive")
   result = gfo.pso(objective, lo, hi, d=10, learning=learning_settings)

Which one to use
----------------

.. todo:: Advice per kind of problem. Source: ``src/pso/learning/README.md``, section 1.

CLPSO
^^^^^

.. todo:: When to use it, and what to watch out for.

ECLPSO
^^^^^^

.. todo:: When to use it, and what to watch out for.

DLS
^^^

.. todo:: When to use it, and the additional evaluations it needs.

.. seealso::

   Theory: :ref:`theory_pso_learning` · API: :class:`gfo.LearningSettings`
