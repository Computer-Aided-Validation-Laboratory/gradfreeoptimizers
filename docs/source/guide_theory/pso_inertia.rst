.. _theory_pso_inertia:

Inertia settings for PSO
========================

.. todo:: The role of the inertia weight in the velocity update.

Fixed curves
------------

.. todo:: What these methods have in common.

``constant``
^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

``linear``
^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

``exponential_1``
^^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

``exponential_2``
^^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

``exponential_regulated``
^^^^^^^^^^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

``logarithmic``
^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

``oscillating``
^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.1.

Random weights
--------------

.. todo:: What these methods have in common.

``random``
^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.2.

``chaotic_linear``
^^^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.2.

``chaotic_random``
^^^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.2.

Weights that react to the swarm
-------------------------------

.. todo:: What these methods have in common.

``success_rate``
^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.3.

``rank``
^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.3.

``global_best``
^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.3.

``iteration_fitness``
^^^^^^^^^^^^^^^^^^^^^

.. todo:: Formula, curve and origin. Source: ``src/pso/inertia/README.md``, section 2.3.

Negative objectives
-------------------

.. todo:: The bounded ratio. Source: ``src/pso/inertia/README.md``, section 3.

.. seealso::

   How to use them: :ref:`algorithms_pso_inertia` · API: :class:`gfo.InertiaSettings`
