fem2geo
=======

*From geomechanical models to structural-geology interpretation.*


.. image:: https://img.shields.io/badge/GitHub-Repository-blue?logo=github
   :target: https://github.com/pabloitu/fem2geo
   :alt: GitHub Repository

.. image:: https://img.shields.io/pypi/pyversions/fem2geo
   :alt: PyPI - Python Version

.. image:: https://img.shields.io/pypi/v/fem2geo
   :target: https://pypi.org/project/fem2geo
   :alt: PyPI - Version

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.19096112.svg
   :target: https://doi.org/10.5281/zenodo.19096112
   :alt: DOI


.. |start| image:: https://img.icons8.com/nolan/64/software-installer.png
   :target: intro/installation.html
   :height: 42px

.. |theory| image:: https://img.icons8.com/nolan/64/literature.png
   :target: intro/theory.html
   :height: 42px

.. |guide| image:: https://img.icons8.com/nolan/64/work.png
   :target: intro/user_guide.html
   :height: 42px

.. |tutorials| image:: https://img.icons8.com/nolan/64/bicycle.png
   :target: tutorials/principal-directions.html
   :height: 42px

.. |jobs| image:: https://img.icons8.com/nolan/64/blocks.png
   :target: auto_examples/01_exploring_a_model.html
   :height: 42px

.. |api| image:: https://img.icons8.com/nolan/64/code--v2.png
   :target: reference/api_reference.html
   :height: 42px



+----------------------------------------------+----------------------------------------------+
| |start| **Installation Guide**               | |tutorials| **Tutorials**                    |
|                                              |                                              |
| |theory| **Theory and Conventions**          | - :ref:`principal-directions`                |
|                                              | - :ref:`fracture`                            |
| |guide| **User Guide**                       | - :ref:`resolved-shear`                      |
|                                              | - :ref:`kostrov`                             |
| |jobs| **Python Examples**                   | - :ref:`tendency`                            |
|                                              | - :ref:`projections`                         |
| |api| **API Reference**                      |                                              |
+----------------------------------------------+----------------------------------------------+

.. admonition:: Quickstart
   :class: tip

   Create an environment and install:

   .. code-block:: console

      $ python -m venv venv
      $ source venv/bin/activate
      $ pip install fem2geo

   Download the tutorials:

   .. code-block:: console

      $ fem2geo download-tutorials

   Navigate to any tutorial on ``tutorials/*`` and run:

   .. code-block:: console

      $ fem2geo config.yaml

What is fem2geo?
----------------

``fem2geo`` is a Python package for structural geology analyses on finite-element and
boundary-element model outputs. It provides a workflow to load model results, extract regions
of interest, project data into the model space, compute geomechanical quantities, and generate
multiple comparisons with geological observations.


.. figure:: _static/overview.png
   :alt: Model section with a site and the principal stress directions at the site
   :width: 100%
   :align: center

   A site (cyan) extracted from an ADELI reverse-fault model, and the principal stress
   directions of its cells (grey) and of their volume-weighted average (red).

Main capabilities
-----------------

- Probe principal stress/strain directions in a selected region
- Compare multiple models at the same location
- Overlay measured fracture datasets
- Compare observed and predicted fault-slip directions
- Compute slip, dilation, and combined tendency fields
- Compare fault-based Kostrov tensors with model stress or strain axes

``fem2geo`` is built on `PyVista <https://pyvista.org>`_ for mesh
handling (and `ParaView <https://www.paraview.org>`_ visualization)
and `mplstereonet <https://github.com/joferkington/mplstereonet>`_
for Schmidt stereonet projection.

Useful links
------------

+---------------------------------------------------------+------------------------------------------+
| .. image:: https://img.icons8.com/nolan/64/github.png   | **GitHub repository**                    |
|   :height: 42px                                         |                                          |
|   :target: https://github.com/pabloitu/fem2geo          |                                          |
+---------------------------------------------------------+------------------------------------------+
| .. image:: https://img.icons8.com/nolan/64/code.png     | **PyPI package**                         |
|   :height: 42px                                         |                                          |
|   :target: https://pypi.org/project/fem2geo             |                                          |
+---------------------------------------------------------+------------------------------------------+
| .. image:: https://img.icons8.com/nolan/64/idea.png     | **Issue tracker**                        |
|   :height: 42px                                         |                                          |
|   :target: https://github.com/pabloitu/fem2geo/issues   |                                          |
+---------------------------------------------------------+------------------------------------------+


.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Get Started

   intro/installation
   intro/theory
   intro/user_guide


.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Tutorials

   tutorials/principal-directions
   tutorials/fracture
   tutorials/resolved-shear
   tutorials/kostrov
   tutorials/tendency
   tutorials/multi-sites
   tutorials/ternary
   tutorials/custom-schema
   tutorials/projections


.. toctree::
   :hidden:
   :caption: Python examples

   auto_examples/01_exploring_a_model
   auto_examples/02_comparing_models


.. toctree::
   :hidden:
   :caption: Help & Reference

   reference/api_reference
   Contributing <https://github.com/pabloitu/fem2geo/blob/main/CONTRIBUTING.md>
   GitHub Repository <https://github.com/pabloitu/fem2geo>
   Getting Help <https://github.com/pabloitu/fem2geo/issues>
   License <https://github.com/pabloitu/fem2geo/blob/main/LICENSE>