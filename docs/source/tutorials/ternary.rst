.. _ternary:

Mechanism Ternary Diagrams
==========================

The ``ternary`` job places the focal mechanisms of a catalog on a ternary diagram of the plunges
of their P, T and B axes, with the normal, reverse and strike-slip end members at the corners.
Two projections are available:

- ``kaverina``: Lambert azimuthal equal-area projection of the octant of the focal sphere
  (Kaverina et al., 1996). Equal areas of the sphere keep equal areas on the diagram.
- ``frohlich``: gnomonic projection, which gives a straight-edged triangle (Frohlich, 1992).

The white lines bound seven classes (N, N-SS, SS-N, SS, SS-R, R-SS, R), after the FMC diagram
(Alvarez-Gomez, 2019). A mechanism is of a pure class where its largest plunge is 67.5° or more.
The class counts of each panel are written to the log, and ``output.table`` saves the plunges and
class of every event.

Each panel can also show the summed Kostrov tensor of its events as a star, and the averaged
tensor of a model site as a mechanism, with P along the most compressive axis.

Basic
-----

The basic configuration reads the nodal planes of the interface catalog shipped with the
tutorials (columns ``strike1``, ``dip1``, ``rake1`` and ``mag`` by default):

.. literalinclude:: ../../../tutorials/9_mechanism_ternary/basic.yaml
   :language: yaml

Groups
------

``group_by`` draws one panel per value of a column. The example uses a synthetic catalog of
three faulting regimes, built by ``tutorials/9_mechanism_ternary/make_synthetic.py``:

.. literalinclude:: ../../../tutorials/9_mechanism_ternary/grouped.yaml
   :language: yaml

.. figure:: ../_static/tutorials/ternary_grouped.png
   :alt: Ternary diagrams by regime
   :width: 100%
   :align: center

   Synthetic mechanisms of three regimes on the Kaverina diagram, sized by magnitude, with the
   Kostrov sum of each group as a star.

Catalog and model
-----------------

With ``model`` and ``site`` the averaged tensor of the site is drawn as a mechanism, so the
faulting style it implies can be compared with the catalog:

.. literalinclude:: ../../../tutorials/9_mechanism_ternary/model.yaml
   :language: yaml

.. figure:: ../_static/tutorials/ternary_model.png
   :alt: Catalog and model stress on a Frohlich diagram
   :width: 70%
   :align: center

   Interface events shallower than 40 km on the Frohlich diagram, their Kostrov sum (star) and
   the stress of a site in the reverse fault model (diamond).

Configuration
-------------

- ``data``, ``columns``: catalog CSV and the names of the strike, dip, rake and magnitude
  columns. Rows without a nodal plane are skipped.
- ``filter``: optional pandas query, e.g. ``"depth < 40 and mag >= 5"``.
- ``group_by``, ``groups``: panel column, and optionally the groups and their order.
- ``projection``: ``kaverina`` or ``frohlich``.
- ``kostrov``: draw the Kostrov sum of each panel.
- ``model``, ``schema``, ``tensor``, ``site``: optional model overlay.
- ``plot.points``: ``size`` of the smallest magnitude, ``size_max``, ``alpha``.

The full reference is the docstring of ``fem2geo.jobs.ternary``.
