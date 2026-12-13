.. _custom_schema:

Models From Other Solvers
=========================

``fem2geo`` reads any VTK file (``.vtu``, ``.vtk``, ``.vtp``) once a schema tells it which
arrays hold the stress and the other fields. This tutorial uses a small synthetic model written
with the array names of a made-up solver, ``toy``, and a user schema for it. Because its stress
field is analytic, the same model is used by the test suite to check the analyses against
closed-form values.

The model
---------

``tutorials/10_custom_schema/make_model.py`` builds a 10 x 10 x 10 km box with a strike-slip
stress state that grows linearly with depth, in Pa, compression negative:

.. math::

   \sigma_v = -\rho g d, \qquad \sigma_H = 1.6\,\sigma_v, \qquad \sigma_h = 0.6\,\sigma_v,

with :math:`\sigma_H` trending N30°E and :math:`\rho = 2700` kg/m³. The six stress components
are stored as cell arrays ``S_xx``, ``S_yy``, ``S_zz``, ``S_xy``, ``S_yz``, ``S_xz``, and a
hydrostatic pore pressure as ``Pf``.

The schema
----------

.. literalinclude:: ../../../tutorials/10_custom_schema/toy_solver.yaml
   :language: yaml

``tensors.stress.components`` maps each component to its array. A packed ``(N, 6)`` array would
be given instead as ``voigt6: <name>``, in the order xx, yy, zz, xy, yz, zx. ``fields`` maps
scalars and vectors to the canonical names listed in :ref:`schemas`. Jobs point to the file
with ``schema: ./toy_solver.yaml``; the schema can also be written inline in a job config.

Principal directions
--------------------

.. literalinclude:: ../../../tutorials/10_custom_schema/principal.yaml
   :language: yaml

.. figure:: ../_static/tutorials/custom_principal.png
   :alt: Principal directions of the synthetic model
   :width: 60%
   :align: center

   :math:`\sigma_1` horizontal at N30°E, :math:`\sigma_2` vertical and :math:`\sigma_3`
   horizontal at N120°E, as prescribed.

Slip tendency with pore pressure
--------------------------------

The configuration below adds the hydrostatic pore pressure at the site depth, in the units of
the model (Pa), and two conjugate vertical faults at 30° from :math:`\sigma_1`:

.. literalinclude:: ../../../tutorials/10_custom_schema/tendency.yaml
   :language: yaml

.. figure:: ../_static/tutorials/custom_tendency.png
   :alt: Slip tendency of the synthetic model
   :width: 60%
   :align: center

   Slip tendency at 5 km depth with hydrostatic pore pressure. The poles of the conjugate
   faults sit near the maxima.

.. figure:: ../_static/tutorials/custom_crossplot.png
   :alt: Dilation v. slip tendency of the synthetic model
   :width: 55%
   :align: center

   Dilation v. slip tendency for all orientations and for the faults.

``resolved_shear.yaml`` in the same folder predicts dextral slip on the plane striking N0°E
and sinistral slip on the plane striking N60°E.

Analytic checks
---------------

``tests/test_analytic.py`` builds this model, reads it through the schema and compares the
averaged principal stresses and directions, :math:`T_s`, :math:`T_d`, :math:`T_{s,max}`, the
pressure to slip, the Wallace-Bott rakes and the Kostrov axes of the conjugate faults with
their closed-form values.
