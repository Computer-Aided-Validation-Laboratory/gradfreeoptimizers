.. _quickstart:

Quickstart
==========

.. The code on this page is from README.md.

.. todo:: One or two sentences: what the reader has at the end of this page.

Your first run
--------------

.. todo:: The three things every run needs: an objective, bounds and the number of dimensions.

.. code-block:: python

   import gfo

   problem = gfo.problems.Ackley()
   result = gfo.pso(problem.evaluate, problem.lo, problem.hi, d=10,
                    n_particles=40, iterations=500)

Read the result
---------------

.. todo:: What the result holds.

.. code-block:: python

   print(result.best_val, result.best_pos)   # best value and position (physical units)
   result.loss_history                       # global best after every iteration
   result.diagnostics.total_s                # timings

Your own objective
------------------

.. todo:: Only the basic idea, then a link to :ref:`guide_objective`.

.. code-block:: python

   import numpy as np

   # Vectorized: points has shape (n, d), return n values.
   def evaluate_bowl(points: np.ndarray) -> np.ndarray:
       return np.sum((points - 0.5) ** 2, axis=1)

   result = gfo.pso(evaluate_bowl, -1.0, 1.0, d=3)

Plot the run
------------

.. todo:: One figure, and a link to :ref:`guide_plots`.

.. code-block:: python

   from pathlib import Path
   from gfo import post

   problem = gfo.problems.Ackley()
   gfo.pso(problem.evaluate, problem.lo, problem.hi, d=2, iterations=120,
           run_dir="run1", save_loss=True, save_history=True)

   post.save_optimizer_figures(Path("run1/optimizer"), Path("run1_figures"))

Try another variant
-------------------

.. todo:: One sentence, and a link to :ref:`algorithms_pso_combining`.

.. code-block:: python

   # CLPSO with a decreasing inertia weight, for problems with many local minima.
   problem = gfo.problems.Rastrigin()
   result = gfo.pso(problem.evaluate, problem.lo, problem.hi, d=10,
                    n_particles=40, iterations=1500,
                    learning=gfo.LearningSettings("comprehensive"),
                    inertia=gfo.InertiaSettings("linear", w_start=0.9, w_end=0.4))

Where to go next
----------------

- :ref:`guide_user`
- :ref:`examples`
- :ref:`algorithms`
