"""
ParamSpace: the parameters of a model evaluation or a fit, given their
descriptions and the properties of a configuration.
"""

import inspect
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

import gbkfit.units
from gbkfit.config import (
    BasicParser, ConfigError, FilePath, InputError, Serializable,
    config_path, load_option, parse_options, parse_options_for_callable,
    resolve_path)
from gbkfit.utils import funcutils
from ._plan import Plan, order_steps
from ._problems import ParamProblem, raise_problems
from ._settings import read_settings, start_elements
from .derived import DerivedValue, ParamFunctions, compile_derived
from .elements import (
    Element, Elements, FreeElement, ParamKind, PropertyConfig, Transforms)
from .expressions import Expression, InvalidExpressionError, name_problems
from .joint_priors import JointPrior, joint_prior_parser
from .keys import element_name, element_names, parse_key
from .modes import ParamMode, param_mode_parser
from .pdescs import ParamDesc, ParamUnit, ValidRange
from .properties import (
    Property, dump_elements, is_list, parse_derived, parse_properties)
from .solves import Solve
from .values import ParamValues


__all__ = [
    'ParamSpace',
    'ParamSpaceConfig',
    'param_space_parser'
]


class _FunctionFile(NamedTuple):
    """
    A function of a Python file.

    Parameters
    ----------
    file : str
        The file.
    func : str
        The name of the function, defined at the top level of the file.
    """

    file: FilePath
    func: str


class ParamSpaceConfig(NamedTuple):
    """
    The configuration of parameters, as ParamSpace.load reads it: the
    schema of its options (see gbkfit.config.schema). Its fields are the
    parameters of from_properties that configurations give (all but
    pdescs, constants and function_names), in their forms in
    configurations.

    Parameters
    ----------
    properties : Mapping
        The property of each parameter, or of some of its elements, by
        its name (with a subscript of its elements, e.g. 'v[0]').
    modes : Mapping, optional
        The modes of vector parameters, by name (see ParamMode).
    transforms : dict, optional
        The function that sets the elements whose property is null.
    priors : Sequence, optional
        The priors on several parameters at once (see JointPrior).
    derived : Mapping, optional
        The derived values, by name: the expression of each, or {expr,
        unit}.
    """

    properties: Mapping[str, PropertyConfig]
    modes: Mapping[str, ParamMode] | None = None
    transforms: _FunctionFile | None = None
    priors: Sequence[JointPrior] | None = None
    derived: Mapping[str, str | Mapping[str, str]] | None = None


class ParamSpace(Serializable):
    """
    The parameters of a model evaluation or a fit: what sets each
    element of each parameter, and their evaluation.

    Each parameter, or some of its elements, is set by an element
    (see elements):

    - a number: the elements are fixed to it
    - Tied: an expression of other parameters and constants, which ties
      the elements to it (e.g. Tied('vmax * 0.9'))
    - FreeElement: the elements are free, with their properties, the
      same for every fitter (e.g. FreeElement(value=1, min=0, max=2))
    - Solved: the elements are solved at each evaluation of an
      objective, from the data, by a solve (see Solve), in the valid
      range of the parameter; only parameters that the model is linear
      in can be
    - Transformed: the transforms function sets the elements
    - a list of these: one for each element

    Configurations give them as properties instead (see from_properties
    and parse_properties): a number, an expression ('vmax * 0.9'), a
    dict of the options of a free element ({'value': 1, 'min': 0, 'max':
    2}, whose attributes whose names start with '*' are lists spread
    over the elements, e.g. {'*value': [1, 2, 3], 'min': 0}), a dict of
    'solve' alone ({'solve': {'type': 'gauss', 'mean': 1, 'std':
    0.5}}), None, or a list of these.

    The keys are the names of the parameters, with a subscript of
    integer constants to select elements of a vector (e.g. 'v[0]',
    'v[-1]', 'v[1:4]', 'v[::2]', 'v[[0, 2, 5]]').

    Expressions can use numbers, the values of parameters and their
    elements, constants, arithmetic, comparisons, conditional
    expressions (a if c else b), a few builtins (abs, min, max, round,
    sum, len), of numpy (np, np.linalg) its ufuncs, numbers, scalar
    types and its functions on arrays (e.g. np.sin, np.pi, np.sum), and
    the scaling relations of gbkfit.relations
    (e.g. relations.log_mhalo_moster13). An expression that reads a
    parameter with a mode reads its decoded values. Expressions and a
    transforms function are mutually exclusive. No expression can read a
    parameter with solved elements, which have no values before the
    objective solves them (their priors are in their solves), and a
    parameter with a mode has none.

    Derived values are quantities that the models compute from the
    parameters, which no expression of them can (e.g. the circular
    velocity of a mass model at 2.2 disk scale lengths): expressions, by
    name, that can also use the functions of the models
    (e.g. 'vcirc(2.2 * mass_stars_rd)'; see ParamFunctions), and the
    derived values before them. The parameters know the names of the
    functions; the functions themselves, which run parts of the models,
    are given where the derived values are evaluated. They are
    evaluated after the parameters (see derived_values), so the
    elements cannot read them; the priors on several parameters can
    (see expression), and the fitters report them.

    Parameters
    ----------
    pdescs : Mapping
        The descriptions of the parameters, by name.
    elements : Mapping
        What sets the elements of the parameters, by key: one element
        for all those of the key, or a list of one for each.
    transforms : Transforms, optional
        A function that sets the Transformed elements. It gets the
        values of all parameters (ParamValues), and sets these.
    constants : Mapping, optional
        Values that expressions can use (e.g. the radial nodes of the
        disks, from the constants() of the models), by name.
    modes : Mapping, optional
        The modes of vector parameters, by name: their elements then set
        coded values (e.g. offsets), which the mode decodes into their
        values (see ParamMode).
    priors : Sequence of JointPrior, optional
        The priors on several parameters at once, which the fitters add
        to those of the free elements.
    derived : Mapping of str to str or DerivedValue, optional
        The derived values, by name, in order: the expression of each,
        or its expression and the unit of its values.
    function_names : Collection of str, optional
        The names of the functions of the models that the derived values
        can use.

    Raises
    ------
    ValueError
        If the elements, constants, modes, transforms, priors or derived
        values are invalid (each at its path; see InputErrors).
    """

    @classmethod
    def load(
            cls,
            info: dict[str, Any],
            pdescs: Mapping[str, ParamDesc],
            constants: Mapping[str, npt.ArrayLike] | None = None,
            function_names: Collection[str] = ()
    ) -> ParamSpace:
        """
        Load the parameters from their configuration: their properties,
        modes, transforms function ({file, func}), priors and derived
        values (see from_properties, and ParamSpaceConfig, of their
        schema).

        Parameters
        ----------
        info : dict
            The configuration.
        pdescs : Mapping
            The descriptions of the parameters, by name.
        constants : Mapping, optional
            The values that expressions can use, by name.
        function_names : Collection of str, optional
            The names of the functions of the models that derived values
            can use.

        Returns
        -------
        ParamSpace
            The parameters.

        Raises
        ------
        ConfigError
            If the configuration is invalid.
        """
        info = dict(info)
        # The properties are not checked against their annotation, whose
        # message would be unreadable: their parsing explains each
        # problem
        properties = info.pop('properties', None)
        if not isinstance(properties, Mapping):
            raise ConfigError(
                "option 'properties' must be a dict of the properties of "
                "the parameters, by key")
        priors = info.pop('priors', None)
        derived = info.pop('derived', None)
        if 'transforms' in info:
            info['transforms'] = load_option(
                _load_transforms, info, 'transforms')
        opts = parse_options_for_callable(
            info, cls.from_properties,
            ignore_params=[
                'pdescs', 'properties', 'constants', 'priors', 'derived',
                'function_names'])
        return cls.from_properties(
            pdescs, properties, **opts, constants=constants, priors=priors,
            derived=derived, function_names=function_names)

    @classmethod
    def from_properties(
            cls,
            pdescs: Mapping[str, ParamDesc],
            properties: Mapping[str, Property],
            transforms: Transforms | None = None,
            constants: Mapping[str, npt.ArrayLike] | None = None,
            modes: Mapping[str, ParamMode] | None = None,
            priors: Sequence[Mapping[str, Any]] | None = None,
            derived: Mapping[str, Any] | None = None,
            function_names: Collection[str] = ()
    ) -> ParamSpace:
        """
        Make the parameters of the properties of a configuration
        (see the class, and parse_properties): the language of
        configurations, whose mistakes are mistakes of the
        configuration.

        Parameters
        ----------
        pdescs : Mapping
            The descriptions of the parameters, by name.
        properties : Mapping
            The properties, by key.
        transforms, constants, modes, function_names
            As those of the class.
        priors : Sequence of dict, optional
            The configurations of the priors on several parameters
            (e.g. {'type': 'gauss', 'expr': 'vt * 0.9', ...};
            see JointPrior).
        derived : Mapping, optional
            The derived values, by name, in order: the expression of
            each, or {expr: ..., unit: ...}.

        Returns
        -------
        ParamSpace
            The parameters.

        Raises
        ------
        ConfigError
            If the properties, priors or derived values are invalid, or
            the parameters are (as those of the class), each at its
            path (see ConfigErrors).
        """
        elements, problems = parse_properties(properties, pdescs)
        # With those of the names, which make keys invalid (e.g. that of
        # a parameter named after a keyword)
        if problems := name_problems(
                pdescs, constants or {}, function_names) + problems:
            raise_problems(problems, ConfigError)
        joint = []
        for i, info in enumerate(priors or []):
            with config_path('priors', i):
                joint.append(joint_prior_parser.load(info))
        space = cls.__new__(cls)
        raise_problems(
            space._build(
                pdescs, elements, transforms, constants, modes, joint,
                parse_derived(derived or {}), function_names),
            ConfigError)
        return space

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(properties=dump_elements(self._given))
        if self._modes:
            info['modes'] = {
                name: param_mode_parser.dump(mode)
                for name, mode in self._modes.items()}
        if self._transforms is not None:
            info['transforms'] = _dump_transforms(self._transforms)
        if self._priors:
            info['priors'] = [
                joint_prior_parser.dump(prior) for prior in self._priors]
        if self._derived.sources:
            info['derived'] = {
                name: expr if (unit := self._derived.units.get(name)) is None
                else dict(expr=expr, unit=gbkfit.units.format_unit(unit))
                for name, expr in self._derived.sources.items()}
        return info

    def __init__(
            self,
            pdescs: Mapping[str, ParamDesc],
            elements: Elements,
            transforms: Transforms | None = None,
            constants: Mapping[str, npt.ArrayLike] | None = None,
            modes: Mapping[str, ParamMode] | None = None,
            priors: Sequence[JointPrior] | None = None,
            derived: Mapping[str, str | DerivedValue] | None = None,
            function_names: Collection[str] = ()
    ):
        raise_problems(
            self._build(
                pdescs, elements, transforms, constants, modes, priors,
                derived, function_names),
            InputError)

    def _build(
            self,
            pdescs: Mapping[str, ParamDesc],
            elements: Elements,
            transforms: Transforms | None,
            constants: Mapping[str, npt.ArrayLike] | None,
            modes: Mapping[str, ParamMode] | None,
            priors: Sequence[JointPrior] | None,
            derived: Mapping[str, str | DerivedValue] | None,
            function_names: Collection[str]
    ) -> list[ParamProblem]:
        """
        Set up the parameters (see the class), and return their
        problems: the constructor raises InputErrors for them, and
        from_properties, whose arguments are of a configuration,
        ConfigErrors.

        Raises
        ------
        TypeError
            If a description is not a ParamDesc, or a prior not a
            JointPrior.
        """
        if bad := [n for n, p in pdescs.items()
                   if not isinstance(p, ParamDesc)]:
            raise TypeError(
                f"the descriptions of these parameters are not ParamDesc: "
                f"{bad}")
        self._pdescs = dict(pdescs)
        self._given = {
            key: list(value) if is_list(value) else value
            for key, value in elements.items()}
        self._transforms = transforms
        self._modes = dict(modes or {})
        self._priors = list(priors or [])
        if bad := [i for i, prior in enumerate(self._priors)
                   if not isinstance(prior, JointPrior)]:
            raise TypeError(f"the priors {bad} are not JointPrior")
        self._function_names = tuple(function_names)
        self._constants = {}
        for name, value in (constants or {}).items():
            value = np.array(value, dtype=float)
            value.flags.writeable = False
            self._constants[name] = value
        # The derived values as given, for with_values
        self._derived_given = dict(derived or {})
        # The names that the elements cannot read, and why
        unavailable = {
            name: "it is a derived value, evaluated after the parameters"
            for name in self._derived_given} | {
            name: "it is a function of the models, which only derived "
                  "values can use"
            for name in self._function_names}
        self._settings, read_problems = read_settings(
            self._given, self._pdescs, self._constants, unavailable)
        self._derived, derived_problems = compile_derived(
            self._derived_given, self._pdescs, self._constants, self._function_names)
        settings = self._settings
        self._free, outside = settings.bounded_free(self._pdescs, self._modes)
        outside = settings.fixed_problems(self._pdescs, self._modes) + outside
        problems = (
            name_problems(self._pdescs, self._constants, self._function_names)
            + read_problems
            + settings.transforms_problems(self._transforms)
            + settings.mode_problems(self._pdescs, self._modes)
            + derived_problems
            + settings.solve_problems(
                self._pdescs, self._modes, self._derived.expressions))
        if problems := problems + outside:
            return problems
        steps, problems = order_steps(settings.ties, self._modes)
        if problems:
            return problems
        self._plan = Plan(
            self._pdescs, settings, steps, self._constants, self._modes,
            self._transforms)
        return self._check_priors()

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return the descriptions of the parameters, by name."""
        return self._pdescs

    def elements(self) -> dict[str, Element | list[Element]]:
        """
        Return what sets the elements of the parameters, by key, as
        given (see the class).
        """
        return dict(self._given)

    def transforms(self) -> Transforms | None:
        """Return the transforms function, if any."""
        return self._transforms

    def modes(self) -> dict[str, ParamMode]:
        """Return the modes of the vector parameters that have one."""
        return self._modes

    def own_settings(self) -> set[str]:
        """
        Return the elements of vectors set apart from the other elements
        of their vector, by element name: by a key with a subscript
        (e.g. 'v[0]'), or by a list of one element for each, but a list
        of free elements that differ only in their starting values
        (e.g. that of '*value' in a configuration, not '*min').
        """
        own = set()
        for key, value in self._given.items():
            parsed = parse_key(key, self._pdescs)
            if parsed is None or parsed.indices is None:
                continue
            if parsed.name != key.strip() or (
                    is_list(value) and not _differ_in_value_only(value)):
                own.update(element_names(parsed.name, parsed.indices))
        return own

    def priors(self) -> list[JointPrior]:
        """Return the priors on several parameters."""
        return list(self._priors)

    def derived(self) -> dict[str, str]:
        """Return the expressions of the derived values, by name."""
        return dict(self._derived.sources)

    def unit(self, name: str) -> ParamUnit | None:
        """
        Return the unit of the values of a parameter or a derived value
        by name, or of an element (e.g. 'vpt_vt[3]'), if it has one
        (see ParamDesc.unit).
        """
        name = name.split('[', 1)[0]
        if name in self._derived.units:
            return self._derived.units[name]
        pdesc = self._pdescs.get(name)
        return None if pdesc is None else pdesc.unit()

    def function_names(self) -> tuple[str, ...]:
        """
        Return the names of the functions of the models that the derived
        values can use.
        """
        return self._function_names

    def expression(
            self,
            source: str,
            functions: ParamFunctions | None = None
    ) -> Callable[[ParamValues], np.ndarray]:
        """
        Return a function of the values of the parameters (see evaluate)
        that evaluates an expression of them, of the constants and of
        the derived values, as those of the properties
        (e.g. 'np.diff(posa)', 'vt[4] * 0.9', 'v22 / 200'), into an
        array of floats. The derived values it reads are evaluated with
        it, with the given functions of the models (see derived_values).

        Raises
        ------
        ValueError
            If the expression is invalid.
        """
        unavailable = {
            name: "it is a function of the models, which only derived "
                  "values can use: derive a value with it (see the option "
                  "derived), and read that"
            for name in self._function_names} | {
            name: "it has solved elements"
            for name in self._settings.solved_names()}
        try:
            expression = Expression(
                source, self._pdescs, self._constants,
                tuple(self._derived.sources), unavailable)
        except InvalidExpressionError as e:
            raise ValueError(f"invalid expression '{source}': {e}") from None
        constants = self._constants
        derived = self._derived

        def evaluate(values: ParamValues) -> np.ndarray:
            namespace = constants | dict(values)
            if expression.uses:
                namespace |= derived.finite(
                    values, functions, expression.uses)
            return np.atleast_1d(np.asarray(
                expression.evaluate(namespace), dtype=float))
        return evaluate

    def kinds(self) -> dict[str, ParamKind]:
        """
        Return what sets each element of each parameter, by element name
        (e.g. 'a', 'v[3]'), in the order of the pdescs.
        """
        return {
            element_name(*e): kind
            for e, kind in self._settings.kinds.items()}

    def free_properties(self) -> dict[str, dict[str, Any]]:
        """
        Return the properties of the free elements as a configuration
        gives them (e.g. to show them; see FreeElement.dump), by element
        name, in the order in which evaluate takes their values.
        """
        return {
            element_name(*e): free.dump()
            for e, free in self._settings.free.items()}

    def free_elements(self) -> dict[str, FreeElement]:
        """
        Return the free elements (their properties for the fitters), by
        element name, in the order in which evaluate takes their values.
        The bounds that they were not given are the ends of the valid
        ranges of their parameters (see FreeElement.within).
        """
        return {element_name(*e): free for e, free in self._free.items()}

    def free_keys(self) -> dict[str, str]:
        """
        Return the key that sets each free element (e.g. 'v' of 'v[3]';
        see elements), by element name.
        """
        return {element_name(*e): self._settings.keys[e] for e in self._free}

    def solves(self) -> dict[str, Solve]:
        """
        Return the solve of each solved element, by element name, in the
        order of the elements (elements of one key share one).
        """
        return {
            element_name(*e): solve
            for e, solve in self._settings.solves.items()}

    def periods(self) -> dict[str, float]:
        """
        Return the period of each element whose values repeat
        (see ParamDesc.period; e.g. 360 for an azimuth in degrees), by
        element name: of all but those of the parameters with a mode,
        whose values are coded.
        """
        return {
            element: period for element in self.kinds()
            if (name := element.split('[', 1)[0]) not in self._modes
            and (period := self._pdescs[name].period()) is not None}

    def free_valid_ranges(self) -> dict[str, ValidRange]:
        """
        Return the valid range of each free element whose value is that
        of its parameter (see ParamDesc), by element name: of all but
        those of the parameters with a mode, whose values are coded.
        """
        return {
            element_name(name, index): self._pdescs[name].valid_range()
            for name, index in self._settings.free
            if name not in self._modes}

    def evaluate(
            self,
            free: Mapping[str, float] | Sequence[float] | None = None,
            solved: Mapping[str, float] | None = None
    ) -> ParamValues:
        """
        Evaluate the parameters.

        Parameters
        ----------
        free : Mapping or Sequence, optional
            The values of the free elements: by element name, or in the
            order of free_properties. By default, their 'value' property
            (e.g. the initial value of a fit).
        solved : Mapping, optional
            The values of the solved elements, by element name
            (e.g. those that an objective solves); those without one
            have their value without data (see Solve.default).

        Returns
        -------
        ParamValues
            The values of all parameters, by name (new arrays each
            time). The values of a parameter with a mode are decoded.

        Raises
        ------
        ValueError
            If the values of the free elements are missing or unknown,
            or values are given for elements that are not solved.
        ParamEvaluationError
            If an expression or the transforms function fails, or a
            value is not finite or outside its valid range.
        """
        return self._plan.evaluate(free, solved)

    def reference(self) -> ParamValues:
        """
        Evaluate the parameters at a reference point: each free element
        at its 'value' (the start of a fit), or else at the median of
        its proper prior (see FreeElement.proper_prior), as samplers,
        which need no 'value', give them. Things that are laid out once
        for all evaluations are laid out there (e.g. the source grids of
        a gravitational lens).

        Returns
        -------
        ParamValues
            The values of all parameters, by name (see evaluate).

        Raises
        ------
        ValueError
            If a free element has neither a 'value' nor a proper prior.
        ParamEvaluationError
            If the evaluation fails (see evaluate).
        """
        return self.evaluate(self.free_reference())

    def free_reference(self) -> dict[str, float]:
        """
        Return the values of the free elements at the reference point
        (see reference), by element name, in the order in which evaluate
        takes them.

        Raises
        ------
        ValueError
            If a free element has neither a 'value' nor a proper prior.
        """
        free = {}
        for element, given in self._settings.free.items():
            name = element_name(*element)
            if (value := given.value()) is None:
                try:
                    value = float(given.proper_prior().ppf(0.5))
                except ValueError as e:
                    raise ValueError(
                        f"free parameter '{name}' has no reference value: "
                        f"give it a 'value', or a prior ({e})") from e
            free[name] = value
        return free

    def without_solved(self, values: ParamValues) -> ParamValues:
        """
        Return values of the parameters with NaN for the solved
        elements, whose values are known only after the objective solves
        them: what reads them before (e.g. a function of the models in a
        derived value) is then NaN too.
        """
        known = dict(values)
        for (name, index), kind in self._settings.kinds.items():
            if kind is not ParamKind.SOLVED:
                continue
            if index is None:
                known[name] = np.nan
            else:
                known[name] = known[name].copy()
                known[name][index] = np.nan
        return known

    def derived_values(
            self,
            values: ParamValues,
            functions: ParamFunctions | None = None,
            names: Collection[str] | None = None
    ) -> ParamValues:
        """
        Evaluate the derived values (see the class), with the functions
        of the models at the values of the parameters.

        Parameters
        ----------
        values : ParamValues
            The values of the parameters (see evaluate).
        functions : ParamFunctions, optional
            The functions of the models, which the derived values that
            call them need.
        names : Collection of str, optional
            The derived values wanted (they are evaluated with those
            they read); all by default.

        Returns
        -------
        ParamValues
            The derived values, by name, in their order: a float for a
            number, an array otherwise (NaN where the models give it,
            e.g. the rotation of a disk where it has no circular orbit).

        Raises
        ------
        ValueError
            If a derived value calls a function of the models, and they
            are not given.
        ParamEvaluationError
            If an expression fails (e.g. a function of the models at
            radii outside its disk).
        """
        return self._derived.evaluate(values, functions, names)

    def derived_elements(
            self,
            values: ParamValues,
            functions: ParamFunctions | None = None
    ) -> dict[str, float]:
        """
        Return the value of each element of each derived value
        (see derived_values, with the given functions of the models), by
        element name (e.g. 'v22', 'vs[1]'; the elements of an array in
        its flat order).

        Raises
        ------
        ValueError
            If a derived value calls a function of the models, and they
            are not given.
        ParamEvaluationError
            If an expression fails.
        """
        elements = {}
        for name, value in self.derived_values(values, functions).items():
            if np.ndim(value) == 0:
                elements[name] = float(value)
                continue
            elements |= {
                element_name(name, i): float(item)
                for i, item in enumerate(np.ravel(value))}
        return elements

    def with_values(self, values: Mapping[str, float]) -> ParamSpace:
        """
        Return a copy of the parameters whose free elements start at the
        given values (their 'value' properties): e.g. the elements of
        the solution of a fit, to start another fit there, with another
        fitter or with other parameters free or tied.

        Parameters
        ----------
        values : Mapping
            The values of elements, by element name (e.g. 'a', 'v[3]').
            Those of a parameter with a mode are its decoded values, all
            of them. Values of elements that are not free here are
            ignored, and free elements without a value keep theirs.

        Returns
        -------
        ParamSpace
            The parameters, with their other elements unchanged.

        Raises
        ------
        ValueError
            If some but not all the values of a parameter with a mode
            are given, or a key of several free elements gets values for
            some of them only, and the others have none.
        """
        elements = start_elements(
            self._given, values, self._settings, self._pdescs, self._modes)
        return ParamSpace(
            self._pdescs, elements, self._transforms, self._constants,
            self._modes, self._priors, self._derived_given,
            self._function_names)

    def element_values(self, values: ParamValues) -> dict[str, float]:
        """
        Return the value of each element of each parameter, by element
        name (e.g. 'a', 'v[3]').

        Parameters
        ----------
        values : ParamValues
            The values of the parameters (see evaluate).

        Returns
        -------
        dict
            The value of each element.
        """
        return {
            element_name(name, index): float(
                values[name] if index is None else values[name][index])
            for name, index in self._settings.kinds}

    def _check_priors(self) -> list[ParamProblem]:
        """
        Return the problems of the priors on several parameters: invalid
        expressions (see JointPrior.residuals).
        """
        problems = []
        for i, prior in enumerate(self._priors):
            try:
                prior.residuals(self)
            except ValueError as e:
                problems.append(ParamProblem(('priors', i), str(e)))
        return problems


def _differ_in_value_only(elements: Sequence[Element]) -> bool:
    """
    Check whether elements are free elements that differ only in their
    starting values.
    """
    if not all(isinstance(e, FreeElement) for e in elements):
        return False
    common = [
        {k: v for k, v in e.dump().items() if k != 'value'}
        for e in elements]
    return all(c == common[0] for c in common)


def _load_transforms(info: dict[str, Any]) -> Transforms:
    """
    Load a transforms function from its file: info is {file, func}.
    """
    opts = parse_options(info, _FunctionFile._fields)
    return funcutils.load_function_from_file(
        resolve_path(opts['file']), opts['func'])


def _dump_transforms(transforms: Transforms) -> dict[str, str]:
    """
    Return the file and the name of a transforms function. It must be
    defined at the top level of a file, from which it loads again. Raise
    TypeError for another function, which has no configuration.
    """
    # The function itself, of the wrapper of a function of a file
    # (see load_function_from_file)
    transforms = inspect.unwrap(transforms)
    code = getattr(transforms, '__code__', None)
    name = getattr(transforms, '__name__', None)
    if (code is None or code.co_filename.startswith('<')
            or getattr(transforms, '__qualname__', None) != name):
        raise TypeError(
            f"the transforms function {transforms!r} cannot be dumped: it "
            f"must be a function defined at the top level of a file")
    return dict(file=code.co_filename, func=name)


param_space_parser = BasicParser(ParamSpace)
