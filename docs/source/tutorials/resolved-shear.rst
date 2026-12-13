.. _resolved-shear:

Resolved-Shear Analysis
=======================

The ``resolved_shear`` job compares the observed slip of faults with the slip predicted by a
model tensor. For each fault the averaged tensor of the site is resolved on the plane, and the
direction of its shear component gives the predicted rake (Wallace-Bott hypothesis when the
tensor is the stress). The fault is drawn as a great circle, the observed and predicted slip as
arrows on it.

Basic
-----

.. literalinclude:: ../../../tutorials/3_resolved_shear/basic.yaml
   :language: yaml

.. code-block:: console

   $ fem2geo basic.yaml

The fault file is a CSV with ``strike``, ``dip`` and ``rake`` columns. Rake follows Aki &
Richards, in (-180, 180]: 90 reverse, -90 normal, 0 left-lateral, 180 right-lateral.

Styled
------

.. literalinclude:: ../../../tutorials/3_resolved_shear/styled.yaml
   :language: yaml

.. figure:: ../_static/tutorials/resolved_shear_styled.png
   :alt: Observed and predicted slip
   :width: 70%
   :align: center

   Observed (red) and predicted (green) slip on the faults of a site in the reverse fault model.
   Each arrow sits on the slip line of its fault and points toward the pole for reverse slip and
   away from it for normal slip.

Configuration
-------------

- ``tensor``: ``stress`` (default), ``strain``, ``strain_rate``, ``strain_plastic`` or
  ``strain_elastic``.
- ``plot.planes``, ``plot.observed``, ``plot.predicted``: line and arrow styles.

The full reference is the docstring of ``fem2geo.jobs.resolved_shear``. Several sites can be
drawn with ``sites.resolved_shear``, see :ref:`multi_sites`.
