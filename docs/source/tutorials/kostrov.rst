.. _kostrov:

Kostrov-Tensor Analysis
=======================

The ``kostrov`` job sums the double couples of a fault population into a Kostrov (1974) tensor,
each fault with unit potency, and compares its principal axes with those of a model tensor at a
site. The angle between each pair of axes is written to the log. When a Kostrov axis is closest to
a model axis of a different rank, a warning reports the swap.

Basic
-----

.. literalinclude:: ../../../tutorials/4_kostrov_analysis/basic.yaml
   :language: yaml

.. code-block:: console

   $ fem2geo basic.yaml

Styled
------

The styled configuration compares the faults with the plastic strain of the model and shows the
P, B and T axes of every fault:

.. literalinclude:: ../../../tutorials/4_kostrov_analysis/styled.yaml
   :language: yaml

.. figure:: ../_static/tutorials/kostrov_styled.png
   :alt: Kostrov axes and model axes
   :width: 70%
   :align: center

   Kostrov axes of the fault population (red) and principal axes of the plastic strain at the
   site (blue). The grey points are the axes of the individual faults.

Configuration
-------------

- ``tensor``: model tensor to compare with (default ``strain``).
- ``plot.kostrov``, ``plot.principals``: styles of the two sets of axes.
- ``plot.fault_axes``: per-fault P, B, T axes, as a scatter or density contours.

The full reference is the docstring of ``fem2geo.jobs.kostrov``. See also :ref:`ternary`, which
places the same Kostrov sum on a ternary diagram of mechanisms.
