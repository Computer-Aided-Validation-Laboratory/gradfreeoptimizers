.. _guide_parallel:

Running on several cores
========================

.. The code on this page is from the docstring of gfo.ParallelSettings and README.md.

.. todo:: When it is worthwhile, and that the result stays the same.

How to use it
-------------

.. todo:: One core is the default. What ``gfo.ParallelSettings()`` does without any arguments.

.. code-block:: python

   parallel_settings = gfo.ParallelSettings(workers=8)
   result = gfo.pso(objective, lo, hi, d=10, parallel=parallel_settings)

Workers and threads
-------------------

.. todo:: The two levels, and which one helps which kind of objective.

The settings
------------

``workers``
^^^^^^^^^^^

.. todo:: What a worker is, and how many to use.

``threads_per_worker``
^^^^^^^^^^^^^^^^^^^^^^

.. todo:: What the threads do, and when more than one is useful.

``groups_per_worker``
^^^^^^^^^^^^^^^^^^^^^

.. todo:: How the swarm is split into groups, and when to use more or fewer.

Which settings to use
---------------------

.. todo::

   A table from the objective to the settings: cheap or expensive, vectorized or one point
   per call, Python or C++. Source: ``README.md``, "How it runs".

What an objective has to fulfil
-------------------------------

.. todo:: Points that don't depend on each other, copies of the objective, objects that can't be copied.

What does not work with workers
-------------------------------

.. todo:: Console output and output files. Source: ``README.md``, "How it runs".

Reproducibility
---------------

.. todo:: What the seed decides, and what never changes a run.

.. seealso::

   :class:`gfo.ParallelSettings` · :doc:`/examples/pso/07_speed_and_reproducibility` ·
   :ref:`benchmarks`
