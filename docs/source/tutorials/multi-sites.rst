.. _multi_sites:

Multiple Sites
==============

Any stereonet job can be run over several sites in one figure by prefixing it with ``sites.``:
``sites.principal_directions``, ``sites.fracture``, ``sites.resolved_shear``, ``sites.kostrov``
and ``sites.tendency``. Each site gets its own panel, the legend is shared, and the tendency
panels share one colorbar. The settings of the inner job are given once at the top level.

.. literalinclude:: ../../../tutorials/6_multiple_sites/tendency_multisite.yaml
   :language: yaml

.. figure:: ../_static/tutorials/sites_tendency.png
   :alt: Dilation tendency at three depths
   :width: 45%
   :align: center

   Dilation tendency at three sites along depth in the reverse fault model.

Configuration
-------------

- ``sites``: one entry per site, with ``center``, ``radius``, an optional ``title`` and, where
  the inner job takes data, ``data``.
- ``plot.grid``: ``[rows, cols]`` of the panels, closest to square by default.
- ``output.per_site: true`` also saves each site as its own figure.

The configurations for the other jobs are in ``tutorials/6_multiple_sites``.
