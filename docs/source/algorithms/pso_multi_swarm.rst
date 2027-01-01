.. _algorithms_pso_multi_swarm:

Multi-swarm PSO
===============

.. todo:: What several swarms change in a run.

How to use it
-------------

.. todo:: One sentence.

.. code-block:: python

   multi_swarm_settings = gfo.MultiSwarmSettings("cooperative", n_swarms=6)
   result = gfo.pso(objective, lo, hi, d=30, multiswarm=multi_swarm_settings)

Which one to use
----------------

.. todo:: Cooperative or hybrid, and when a single swarm is better.

How many swarms
---------------

.. todo:: How to choose ``n_swarms``, and the order of the parameters.

Comparing runs fairly
---------------------

.. todo:: The evaluations of an iteration, and comparing at the same ``result.evaluations``.

.. seealso::

   Theory: :ref:`theory_pso_multi_swarm` · API: :class:`gfo.MultiSwarmSettings`
