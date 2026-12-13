.. _fracture:

Fracture Analysis
=================

The ``fracture`` job compares measured fracture orientations with the principal directions of a
model tensor at a site. Fracture poles are drawn on top of the averaged principal axes, so it can
be checked whether the fractures open normal to :math:`\sigma_3`, or how they relate to the
other axes.

Basic
-----

.. literalinclude:: ../../../tutorials/2_fracture_analysis/basic.yaml
   :language: yaml

.. code-block:: console

   $ fem2geo basic.yaml

The data file is a CSV with ``strike`` and ``dip`` columns (right-hand rule).

Styled
------

The styled configuration adds the per-cell principal directions as a grey cloud and changes the
pole and axis styles:

.. literalinclude:: ../../../tutorials/2_fracture_analysis/styled.yaml
   :language: yaml

.. figure:: ../_static/tutorials/fracture_styled.png
   :alt: Fracture poles and principal directions
   :width: 70%
   :align: center

   Fracture poles (blue crosses) and the principal stress directions of a site in the normal
   fault model. The poles cluster around :math:`\sigma_3`, as expected for opening-mode
   fractures.

Configuration
-------------

- ``tensor``: tensor whose principal directions are drawn (default ``stress``). The cell cloud
  follows the same tensor.
- ``site.data``: fracture CSV, relative to the config file.
- ``plot.principals``, ``plot.cell_principals``: as in :ref:`principal-directions`.
- ``plot.poles``: matplotlib marker style of the fracture poles.

The full reference is the docstring of ``fem2geo.jobs.fracture``. Several sites can be drawn in
one figure with ``sites.fracture``, see :ref:`multi_sites`.
