.. _tendency:

Tendency Plots
==============

The ``tendency`` job evaluates a resolved-stress index for every plane orientation, using the
volume-averaged stress of a site, and draws it on a stereonet of poles. Measured faults or
fractures can be drawn on top. The definitions and their interpretation are in
:doc:`../intro/theory` (section 3). In short, with effective stresses taken compression positive:

- ``slip``: slip tendency :math:`T_s = \tau / \sigma_n'` (Morris et al., 1996). Planes with
  :math:`T_s \geq \mu` are critically stressed. ``normalize: true`` gives
  :math:`T_s / T_{s,max}`, which ranks orientations within one stress state only.
- ``dilation``: dilation tendency :math:`T_d` (Ferrill et al., 1999), between 0 and 1.
- ``summarized``: :math:`T_{SD} = T_s + T_d` (Jolie et al., 2016).
- ``pressure_to_slip``: :math:`\sigma_n' - \tau / \mu`, the pore pressure increase that brings a
  plane to Coulomb slip, in stress units.

Slip tendency
-------------

.. literalinclude:: ../../../tutorials/5_tendency_plot/slip.yaml
   :language: yaml

.. figure:: ../_static/tutorials/tendency_slip.png
   :alt: Slip tendency
   :width: 70%
   :align: center

   Slip tendency at a site of the reverse fault model, with the observed faults as poles.

Summarized tendency
-------------------

.. literalinclude:: ../../../tutorials/5_tendency_plot/summarized.yaml
   :language: yaml

.. figure:: ../_static/tutorials/tendency_summarized.png
   :alt: Summarized tendency
   :width: 70%
   :align: center

   Summarized tendency :math:`T_{SD}` at the same site, with fracture poles.

Pressure to slip and cross-plot
-------------------------------

.. literalinclude:: ../../../tutorials/5_tendency_plot/pressure.yaml
   :language: yaml

.. figure:: ../_static/tutorials/tendency_pressure.png
   :alt: Pressure to slip
   :width: 70%
   :align: center

   Pore pressure increase needed for slip with 20 MPa of pore pressure and :math:`\mu = 0.6`.
   Red orientations are already beyond frictional failure.

``plot.crossplot: true`` also writes :math:`T_d` against :math:`T_s` for every orientation,
coloured by dip, with the data planes on top (Ferrill et al., 2020):

.. figure:: ../_static/tutorials/tendency_crossplot.png
   :alt: Dilation v. slip tendency
   :width: 60%
   :align: center

   Dilation v. slip tendency at the same site. The dashed line is the friction coefficient.

Configuration
-------------

- ``variant``: ``slip``, ``dilation``, ``summarized`` or ``pressure_to_slip``.
- ``pore_pressure``: positive, in the stress units of the model (default 0).
- ``friction``: friction coefficient for ``pressure_to_slip`` and the cross-plot (default 0.6).
- ``normalize``: slip only, divide by :math:`T_{s,max}`.
- ``lithostatic``: adds a lithostatic reference stress for models that store only the tectonic
  perturbation, see :doc:`../intro/user_guide`.
- ``plot.colorbar``: ``cmap``, ``levels`` (number of bins or bin edges), ``vmin``, ``vmax``.
  Values beyond the range, and infinite tendencies on planes with non-compressive effective
  normal stress, take the colour of the end of the bar.

Two guard rails are written to the log: the share of orientations with infinite tendency, and a
warning when the least compressive effective stress of the site is not compressive.

The full reference is the docstring of ``fem2geo.jobs.tendency``. Several sites share one
colorbar with ``sites.tendency``, see :ref:`multi_sites`.
