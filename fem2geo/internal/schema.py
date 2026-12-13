import yaml
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Optional

__all__ = ["ScalarEntry", "TensorEntry", "ModelSchema"]

@dataclass
class ScalarEntry:
    """
    Single scalar or vector field mapping.

    Parameters
    ----------
    canonical : str
        Internal fem2geo name for this field.
    solver_key : str
        Array name used by the solver output file.
    """
    canonical:  str
    solver_key: str


@dataclass
class TensorEntry:
    """
    Symmetric 3x3 tensor mapping.

    Either ``voigt6`` (single packed array, Voigt order
    [xx, yy, zz, xy, yz, zx]) or ``components`` (dict of component
    labels to solver array names) must be set, not both.

    Parameters
    ----------
    canonical : str
        Internal fem2geo name for this tensor.
    voigt6 : str, optional
        Solver array name for the packed (N, 6) representation.
    components : dict[str, str], optional
        Map from component label to solver array name.
    """
    canonical:  str
    voigt6:     Optional[str]            = None
    components: Optional[dict[str, str]] = None

    @property
    def is_packed(self) -> bool:
        return self.voigt6 is not None


@dataclass
class ModelSchema:
    """
    Translates between solver-specific array names and canonical fem2geo names.

    Parameters
    ----------
    name : str
        Schema identifier (e.g. solver name).
    fields : dict[str, ScalarEntry]
        Scalar and vector field mappings.
    tensors : dict[str, TensorEntry]
        Symmetric tensor mappings, keyed by canonical name.
    lithostatic : dict, optional
        Reference stress added to the solver stress, for outputs that hold only the
        tectonic perturbation. See :meth:`fem2geo.model.Model.lithostatic`.
    """
    name:    str
    fields:  dict[str, ScalarEntry]
    tensors: dict[str, TensorEntry] = field(default_factory=dict)
    lithostatic: Optional[dict] = None

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSchema":
        """
        Build a schema from a raw config dictionary.

        Parameters
        ----------
        d : dict
            Schema definition, normally loaded from YAML.

        Returns
        -------
        ModelSchema
        """
        fields = {}
        for canonical, spec in d.get("fields", {}).items():
            solver_key = spec["field"] if isinstance(spec, dict) else spec
            fields[canonical] = ScalarEntry(canonical, solver_key)

        tensors = {}
        for canonical, spec in d.get("tensors", {}).items():
            tensors[canonical] = TensorEntry(
                canonical=canonical,
                voigt6=spec.get("voigt6"),
                components=spec.get("components"),
            )

        return cls(
            name=d.get("solver", "custom"),
            fields=fields,
            tensors=tensors,
            lithostatic=d.get("lithostatic"),
        )

    @classmethod
    def from_yaml(cls, path) -> "ModelSchema":
        """
        Load a schema from a YAML file on disk.

        Parameters
        ----------
        path : str or Path
            Path to the YAML schema file.

        Returns
        -------
        ModelSchema
        """
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)

    @classmethod
    def builtin(cls, name: str) -> "ModelSchema":
        """
        Load one of the bundled schemas by name.

        Parameters
        ----------
        name : str
            Schema name (e.g. ``"adeli"``). Must match a YAML file
            under ``fem2geo/internal/schemas/``.

        Returns
        -------
        ModelSchema

        """
        p = Path(__file__).parent / "schemas" / f"{name}.yaml"
        if not p.exists():
            available = [
                f.stem for f in
                (Path(__file__).parent / "schemas").glob("*.yaml")
            ]
            raise ValueError(f"No built-in schema '{name}'. Available: {available}")
        return cls.from_yaml(p)

    @classmethod
    def load(cls, arg, base_dir=None, lithostatic=None) -> "ModelSchema":
        """
        Load a schema from a built-in name, a file path, an inline
        dict, or pass through an existing instance.

        - If ``arg`` is already a ``ModelSchema``, return it unchanged.
        - If ``arg`` is a dict, build a schema from it directly.
        - If ``arg`` looks like a path (contains a separator or ends
          in ``.yaml`` / ``.yml``), resolve against ``base_dir`` and
          load the YAML file.
        - Otherwise treat it as a built-in schema name.

        Parameters
        ----------
        arg : str or Path or dict or ModelSchema
            Built-in name, path to a YAML file, inline schema
            definition, or a schema instance.
        base_dir : str or Path, optional
            Directory used to resolve relative paths. Usually the
            directory of the config file that referenced the schema.
        lithostatic : dict, optional
            Reference stress options. Overrides the schema's own block.

        Returns
        -------
        ModelSchema
        """
        if isinstance(arg, cls):
            schema = arg if lithostatic is None else replace(arg)
        elif isinstance(arg, dict):
            schema = cls.from_dict(arg)
        else:
            s = str(arg)
            looks_like_path = (
                s.endswith(".yaml") or s.endswith(".yml") or "/" in s or "\\" in s
            )
            if looks_like_path:
                p = Path(s)
                if not p.is_absolute() and base_dir is not None:
                    p = Path(base_dir) / p
                schema = cls.from_yaml(p.resolve())
            else:
                schema = cls.builtin(s)

        if lithostatic is not None:
            schema.lithostatic = lithostatic
        return schema