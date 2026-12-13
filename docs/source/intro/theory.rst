Theory
======

1. Mechanical models
--------------------

1.1 Mechanical problem
^^^^^^^^^^^^^^^^^^^^^^

Let :math:`\Omega_t \subset R^3` be the spatial domain at time :math:`t`.
The mechanical problem in the quasi-static regime consists in finding the velocity field :math:`\dot u(t,x)` and the stress field :math:`\sigma(t,x)` solutions of:

        :math:`\nabla \cdot \mathbf{\sigma} + \rho\mathbf{g} = 0 \in \mathbf{\Omega}_t`,

        :math:`\frac{D\mathbf{\sigma}}{Dt}= \mathcal{M}(\mathbf{\sigma} (t),\mathbf{d},\dots )`  \in :math:`\mathbf{\Omega}_t`,

        :math:`\dot u = \dot u_0 \text{ on }  \Gamma_{u,t} ,` and :math:`\mathbf{\sigma}\cdot \mathbf{n} = F_0 \text{ on } \Gamma_{\sigma, t}`.


.. image:: ../../figures_muriel/potatoe_text.jpg
   :height: 300px

In this set of equations, :math:`\rho` is the density, :math:`\mathbf{g}` the vector of gravity acceleration, :math:`\mathbf{d}=\frac{1}{2}(\nabla \dot u + \nabla \dot u^T)`  the strain rate tensor, also written as :math:`\mathbf{\dot \epsilon}(t),  \Gamma_{u,t}` and :math:`\Gamma_{\sigma , t }` are parts of the boundary with a given velocity :math:`(\dot u_0)` and the traction vector (:math:`F_0`), and :math:`\frac{D\sigma}{Dt}` is an objective time derivative of :math:`\sigma` (Jaumann rate)  defined as:

         :math:`\frac{D\sigma}{Dt}=\dot \sigma - \omega \sigma + \sigma \omega`,  with :math:`\omega = (\nabla v − \nabla v^T)` the corotational rate tensor.

 :math:`\mathcal{M}` represents a functional constitutive law that corresponds to an elastic, elasto-plastic or elasto-visco-plastic rheology defined as:

         :math:`\mathcal{M}(\mathbf{\sigma}, \mathbf{d}, \mathbf{d_p}) = 2G ( \mathbf{d}-\mathbf{d_p}) + \lambda  tr( \mathbf{d}-\mathbf{d_p}) \mathbf{I} -\frac{G}{\eta} \mathbf{dev \sigma}`,

where :math:`{\mathbf{d_p}}` is the plastic part of  :math:`\mathbf{d}`, :math:`\mathbf{I}` is the identity tensor, :math:`tr` the trace operator, :math:`G` and :math:`\lambda` are the Lamé parameters and :math:`\eta` is the viscosity.  :math:`\mathbf{dev \sigma}` is the deviatoric part of :math:`\mathbf{\sigma}`.

1.2 Elastic, viscous and plastic rheologies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Various elasto-visco-plastic rheologies can be accounted for numerically. The Drucker-Prager shear failure criterion and the tensile failure criterion are commonly used to define plastic yielding, and are defined with a friction angle `φ`, a cohesion `C`, and a tensile strength :math:`T` leading to the following yield envelopes:

     :math:`{f}_{DP} =J(\mathbf{s}) + \alpha {I}_{1} - {p}_0`  and   :math:`{f}_{T} ={I}_{1} - T`,

where :math:`{I}_{1}=tr(\mathbf{\sigma})` is the first invariant of the stress tensor and :math:`J(\mathbf{s})` is the second invariant of the deviatoric stress tensor, with :math:`\mathbf{s}=\mathbf{\sigma}-p` and :math:`p` is the mean stress (or pressure). The same invariants characterize the strain tensor :math:`\mathbf{\varepsilon}`.  Conventionnally, negative stress and strain values correspond to compression and "shortening". Parameters  :math:`\alpha=\frac{6sin \phi}{3-sin \phi}` and :math:`p_0=\alpha.C.tan \phi`.


The plastic part of the strain rate tensor   :math:`\mathbf{d_p}=\mathbf{d}-\mathbf{d_e}` is given by the non-associative flow rule:

     :math:`\mathbf{d_p} = \lambda_p \cdot \frac{\partial G(\sigma)}{\partial \sigma}`, and :math:`G(\sigma) = J(\sigma) + \frac{6sin\psi}{3-sin\psi} \cdot I_1(\sigma)`,

where :math:`G`  is the plastic potential, :math:`\psi` is the dilatancy angle, and :math:`\lambda_p` is the plastic multiplier.


Maxwell visco-elasticity in turn relates the deviatoric stress :math:`s` and the strain rate :math:`d`. The effective viscosity obeys a power law rheology, where the viscous deviatoric strain rate corresponds to:

      :math:`d_v = \gamma_0 \cdot J(s)^{n-1} \cdot e^{\frac{Q-LV}{RT}} \cdot s`,

where :math:`\gamma_0` is the initial fluidity, the inverse of a non-linear viscosity. :math:`T` is the absolute temperature at the onset of the model, :math:`R` is the ideal gas constant, and :math:`Q`, :math:`L` and :math:`n` are material activation energy, activation volume and power-law exponent.




1.3 Numerical implementation with ADELI
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^


ADELI  (Hassani et al., 1997,Chery et al., 2001) is a 3D Finite Element algorithm developed to solve the differential equations of quasi-static equilibrium and mass conservation using a time-explicit dynamic Relaxation Method (Cundall & Board, 1988). This method is well known for being able to track the onset and the development of localized elasto-plastic deformation. ADELI has been widely used to simulate a variety of tectono-volcanic and geodynamic settings (e.g., Cerpa et al, 2015, Gerbault et al., 2018, Ruz-Ginouves et al., 2021, Novoa et al. 2019, 2022).

The three-dimensional space is discretized with tetrahedra, forming an unstructured mesh generated using the `GMSH <https://www.gmsh.info>`_ software (Geuzaine and Lemacle, 2009).

More details regarding the equations and method can be found in eg. Chery et al.  (2001) or Cerpa et al. (2015).

1.4 Other mechanical approaches: FEniCS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Saez et al. (2023)  addressed the first-order, time-dependent control that an active strike-slip crustal fault can exert on a nearby geothermal reservoir, by implementing a poro-elasto-plastic Finite Element Method (FEM) based on the Python opensource library FEniCS (Alnaes et al., 2015).

A fully-coupled poro-elasto-plastic formulation is implemented, considering solid and fluid as a continuum that satisfies the two main equations of mass balance and Darcy flow, which are solved for solid displacement :math:`\mathbf{u}` and fluid pressure :math:`{p}`.

More details can be found in Saez et al. (2023).


2. Slip and Dilation Tendencies
-------------------------------

Slip and Dilation Tendency analyses are used to assess the potential for fault reactivation, slip, or fluid flow in rock masses. It is used in geothermal energy, hydrocarbon extraction, CO₂ sequestration, and mining to evaluate the stability of faults and fractures under stress changes (e.g. Barton & Zoback, 1994; Ritz and Taboada, 1993; Morris et al., 1996;  Zoback, 2007; Jolie et al., 2015).
This method is often visualized using stereonets (stereoplots), which are projections of geological data (like fault orientations) onto a 2D plane for analysis.

In Fem2Geo we inform slip and dilation tendencies obtained out of the resulting stress orientations produced element wise throughout the modeled domain, in the aim to compare them with available "real" data sets.


2.1 Definitions
^^^^^^^^^^^^^^^

All indices use the effective stresses :math:`\sigma_i' = \sigma_i - p_f`, taken compression positive, with :math:`\sigma_1' \geq \sigma_2' \geq \sigma_3'` and :math:`p_f` the pore fluid pressure. :math:`\sigma_n'` and :math:`\tau` are the effective normal stress and the shear stress magnitude resolved on a plane. In fem2geo the stress is the volume-averaged tensor of a site.

* **Slip tendency** (Morris et al., 1996; Moeck et al., 2009) is the ratio of resolved shear stress to effective normal stress:

  .. math::

     T_s = \frac{\tau}{\sigma_n'}

  For a cohesionless surface, slip occurs when :math:`T_s` reaches the coefficient of static friction :math:`\mu`. Surfaces with :math:`T_s \geq \mu`, commonly :math:`\mu \approx 0.6`, are considered critically stressed (Ferrill et al., 2020). :math:`T_s` diverges as :math:`\sigma_n' \to 0` and is infinite for planes with non-compressive effective normal stress.

  Morris et al. (1996) display :math:`T_s` as a fraction of its maximum over all orientations, :math:`T_s / T_{s,max}`. The maximum lies at the tangent from the origin to the outer Mohr circle,

  .. math::

     T_{s,max} = \frac{\sigma_1' - \sigma_3'}{2\sqrt{\sigma_1' \sigma_3'}},

  which follows from the Mohr construction and is defined only when :math:`\sigma_3' > 0`. The normalized value ranks orientations within one stress state. It does not indicate how close a plane is to failure and cannot be compared between stress states or sites.

* **Dilation tendency** (Ferrill et al., 1999) normalizes the effective normal stress by the differential stress:

  .. math::

     T_d = \frac{\sigma_1' - \sigma_n'}{\sigma_1' - \sigma_3'}

  It ranges from 0 for planes normal to :math:`\sigma_1` to 1 for planes normal to :math:`\sigma_3`, and does not depend on pore pressure.

* **Summarized slip and dilation tendency** (Jolie et al., 2016) is the sum of both indices:

  .. math::

     T_{SD} = T_s + T_d

  It inherits the divergence of :math:`T_s` at low effective normal stress.

* **Pressure to slip** is the pore pressure increase that brings a cohesionless plane to the Coulomb condition :math:`\tau = \mu \sigma_n'`:

  .. math::

     \Delta p = \sigma_n' - \frac{\tau}{\mu}

  It follows from the Coulomb criterion rather than from a tendency definition, stays finite for all orientations, and is expressed in stress units. Negative values mark planes beyond frictional failure. Moeck et al. (2009) express the reactivation of a geothermal reservoir in terms of this additional pore pressure.

* **Stereoplots** show each index for all plane orientations as poles on a lower-hemisphere equal-area stereonet, together with the principal stress axes (:math:`\sigma_1, \sigma_2, \sigma_3`) and the poles of measured faults or fractures.

.. image:: ../../figures_muriel/Jolie2015_sliptendency.jpg
   :height: 300px
.. image:: ../../figures_muriel/Jolie2015_dilatendency.jpg
   :height: 300px
   :alt: Examples of Slip and dilation tendency analyses, from Jolie et al., 2015.


2.2 Combined slip and dilation tendencies and other stress ratio representations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Ferrill et al. (2020) interpret slip and dilation tendencies jointly in a :math:`T_d` v. :math:`T_s` cross-plot, where the failure or reactivation mode of a surface varies predictably: tensile and hybrid failure at high :math:`T_d`, shear failure at high :math:`T_s` and moderate to high :math:`T_d`, and compactive shear or compactive failure at low :math:`T_d`. The tendency job writes this cross-plot with ``plot.crossplot: true``.


.. image:: ../../figures_muriel/stressratios_figsGabi.jpg
   :height: 300px
   :alt: Stress ratios for distinct tectonic contexts, modified from Ritz et al., 1993.
   :align: center

3. Kostrov tensor and focal mechanism diagrams
----------------------------------------------

A population of faults with known slip is summarized by a Kostrov (1974) tensor. In
``fem2geo`` each fault, with unit normal :math:`\mathbf{n}` pointing to the hanging wall and
unit slip :math:`\mathbf{s}` of the hanging wall, contributes the symmetric dyad

.. math::

   \mathbf{K} = \sum_k \tfrac{1}{2}\left(\mathbf{s}_k \otimes \mathbf{n}_k
   + \mathbf{n}_k \otimes \mathbf{s}_k\right),

with every fault at unit weight. The eigenvectors of :math:`\mathbf{K}` are the bulk shortening,
intermediate and extension axes of the population, which the ``kostrov`` job compares with the
principal axes of a model tensor.

The same dyad defines the P, T and B axes of a single double couple,
:math:`P = (\mathbf{n} - \mathbf{s})/\sqrt{2}`, :math:`T = (\mathbf{n} + \mathbf{s})/\sqrt{2}`
and :math:`B = \mathbf{n} \times \mathbf{s}`. The plunges of the three axes place a mechanism
on a ternary diagram with normal, reverse and strike-slip end members at the corners, either
with the gnomonic projection of Frohlich (1992) or the equal-area projection of Kaverina et al.
(1996). The ``ternary`` job draws catalogs on these diagrams, with the class regions of the FMC
classification (Alvarez-Gomez, 2019), and places the averaged tensor of a model site on the same
diagram by taking P, B and T along its most compressive, intermediate and least compressive
principal directions.

References
----------

Alnaes, M., Blechta, J., Hake, J., Johansson, A., Kehlet, B., Logg, A., ... & Wells, G. N. (2015). The FEniCS project version 1.5. Archive of numerical software, 3(100).

Alvarez-Gomez, J. A. (2019). FMC—Earthquake focal mechanisms data management, cluster and classification. SoftwareX, 9, 299-307. https://doi.org/10.1016/j.softx.2019.03.008.

Barton, C. A., & Zoback, M. D. (1994). Stress perturbations associated with active faults penetrated by boreholes: Possible evidence for near‐complete stress drop and a new technique for stress magnitude measurement. Journal of Geophysical Research: Solid Earth, 99(B5), 9373-9390. https://doi.org/10.1029/93JB03359.

Cerpa, N. G., R. Araya, M. Gerbault, and R. Hassani, 2015: Relationship between slab dip and topography segmentation in an oblique subduction zone: Insights from numerical modeling. Geophysical Research Letters, 42 (14), 5786–5795, doi:10.1002/2015GL064047.

Chery, J., M. D. Zoback, and R. Hassani, 2001: An integrated mechanical model of the San Andreas fault in central and northern California. Journal of Geophysical Research: Solid Earth, 106 (B10), 22 051–22 066, doi:10.1029/2001jb000382.

Cundall, P., and M. Board, 1988: A microcomputer program for modeling large-strain plasticity problems. Prepared for the 6th International Congress on Numerical Methods in Geomechanics, 1988.

Ferrill, D. A., Winterle, J., Wittmeyer, G., Sims, D., Colton, S., Armstrong, A., & Morris, A. P. (1999). Stressed rock strains groundwater at Yucca Mountain, Nevada. GSA Today, 9(5), 1-8.

Ferrill, D. A., Smart, K. J., & Morris, A. P. (2020). Fault failure modes, deformation mechanisms, dilation tendency, slip tendency, and conduits v. seals. Geological Society, London, Special Publications, 496, 75-98. https://doi.org/10.1144/SP496-2019-7.

Frohlich, C. (1992). Triangle diagrams: ternary graphs to display similarity and diversity of earthquake focal mechanisms. Physics of the Earth and Planetary Interiors, 75, 193-198.

Gerbault, M., R. Hassani, C. Novoa Lizama, and A. Souche, 2018: Three-Dimensional Failure Patterns Around an Inflating Magmatic Chamber. Geochemistry, Geophysics, Geosystems, 19 (3),654, 749–771, doi:10.1002/2017GC007174.

Geuzaine, C., and J.-F. Remacle, 2009: Gmsh: A 3-d finite element mesh generator with built-in pre- and post-processing facilities. International Journal for Numerical Methods in Engineering,79 (11), 1309–1331, doi:https://doi.org/10.1002/nme.2579.


Hassani, R., D. Jongmands, and J. Chery, 1997: Study of plate deformation and stress in subduction processes using two-dimensional numerical modes. J. Geophys. Res., 102.

Jolie, E., Moeck, I., & Faulds, J. E. (2015). Quantitative structural–geological exploration of fault-controlled geothermal systems—a case study from the Basin-and-Range Province, Nevada (USA). Geothermics, 54, 54-67. https://doi.org/10.1016/j.geothermics.2014.10.003.

Jolie, E., Klinkmueller, M., Moeck, I., & Bruhn, D. (2016). Linking gas fluxes at Earth's surface with fracture zones in an active geothermal field. Geology, 44(3), 187-190. https://doi.org/10.1130/G37412.1.

Kaverina, A. N., Lander, A. V., & Prozorov, A. G. (1996). Global creepex distribution and its relation to earthquake-source geometry and tectonic origin. Geophysical Journal International, 125(1), 249-265.

Kostrov, B. V. (1974). Seismic moment and energy of earthquakes, and seismic flow of rock. Izvestiya, Academy of Sciences, USSR, Physics of the Solid Earth, 1, 23-40.

Moeck, I., Kwiatek, G., & Zimmermann, G. (2009). Slip tendency analysis, fault reactivation potential and induced seismicity in a deep geothermal reservoir. Journal of Structural Geology, 31(10), 1174-1182. https://doi.org/10.1016/j.jsg.2009.06.012.

Morris, A., Ferrill, D. A., Henderson, D. B. (1996). Slip-tendency analysis and fault reactivation. Geology, 24(3), 275-278. DOI: 10.1130/0091-7613(1996)024<0275:STAAFR>2.3.CO;2


Novoa, C., and Coauthors, 2019: Viscoelastic relaxation : A mechanism to explain the decennial large surface displacements at the Laguna del Maule silicic volcanic complex. Earth Planet. Sci. Lett., 521, 46–59, doi:10.1016/j.epsl.2019.06.005.

Novoa, C., and Coauthors, 2022: The 2011 Cordon Caulle eruption triggered by slip on the Liquine-Ofqui fault system. Earth and Planetary Science Letters, 583, doi:10.1016/j.epsl.2022.117386.

Ritz, J. F., & Taboada, A. (1993). Revolution stress ellipsoids in brittle tectonics resulting from an uncritical use. Bull. Soc. Geol. France, 64(4), 519-531.

Ruz Ginouves, J., M. Gerbault, J. Cembrano, P. Iturrieta, F. Saez Leiva, C. Novoa, and R. Hassani, 2021: The interplay of a fault zone and a volcanic reservoir from 3D elasto-plastic models: Rheological conditions for mutual trigger based on a field case from the Andean Southern Volcanic Zone. Journal of Volcanology and Geothermal Research, 418, doi:10.1016/j.jvolgeores.2021.107317.

Sáez-Leiva, F., Hurtado, D. E., Gerbault, M., Ruz-Ginouves, J., Iturrieta, P., & Cembrano, J. (2023). Fluid flow migration, rock stress and deformation due to a crustal fault slip in a geothermal system: A poro-elasto-plastic perspective. Earth and Planetary Science Letters, 604, https://doi.org/10.1016/j.epsl.2023.117994.

Zoback, M. D. (2007). Reservoir Geomechanics. Cambridge University Press.