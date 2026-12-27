"""
The objects that configurations describe (see Serializable, and
TypedSerializable for those of a family), and their constructors: each
option of a configuration is a parameter of a constructor of the class
of the object, __init__ or a named one (e.g. from_file;
see Serializable.config_constructors).
"""

import abc
import copy
import importlib.util
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Self

from gbkfit.utils import funcutils
from .errors import ConfigError, quoted_names


__all__ = [
    'Serializable',
    'TypedSerializable',
    'constructor_name',
    'constructor_of',
    'constructor_own_options',
    'describe_typed_class',
    'missing_modules',
    'option_names',
    'option_titles',
    'option_unset',
    'start_config'
]


class Serializable(abc.ABC):
    """
    An object that can be loaded from, and dumped to, a configuration.
    """

    # The constructors that configurations call, by name: '__init__' or
    # named ones (e.g. 'from_file'). A configuration has the options of
    # one of them, which it is the only one to have
    # (see constructor_name)
    config_constructors: tuple[str, ...] = ('__init__',)

    # The options of its configurations that are not those of its
    # config_constructors, or are in other forms, and their types, which
    # its load reads (e.g. the drivers of the placements of workers,
    # which configurations name instead of giving the Drivers)
    config_options: ClassVar[Mapping[str, Any]] = {}

    # The titles of its options for people, by option (e.g. 'Rings' for
    # rnodes): sentence case, ASCII, at most 40 characters. Those of its
    # bases are its own too (see option_titles); its schema gives them
    config_titles: ClassVar[Mapping[str, str]] = {}

    # What it does without an option (its default None), for people, by
    # option, where 'none' would not say it (e.g. 'half of the steps'
    # for the burn-in of a sampler): in few words, ASCII. Those of its
    # bases are its own too (see option_unset); its schema gives them
    config_unset: ClassVar[Mapping[str, str]] = {}

    # The options of its configurations that name other things of the
    # configuration that holds it, by option, with the option there
    # whose items they name (e.g. 'components' for the component that a
    # mass component follows, one of those of its galaxy); its schema
    # says so
    config_references: ClassVar[Mapping[str, str]] = {}

    # The options that a new one starts with (see start_config): those
    # that it requires and no default gives (e.g. the zmax of a height
    # trait), but those that only its configuration can give (the files
    # of its data, its name, the names of the things it refers to), and
    # those that make it of use at once (e.g. the motions of a disk of
    # lines). Those of its bases that it takes are its own too, its own
    # over theirs (a base can start an option that only some of its
    # subclasses take, e.g. the direction of the velocity traits), but
    # those it gives None (left to their defaults); its schema gives
    # them
    config_start: ClassVar[Mapping[str, Any]] = {}

    # The modules it needs beyond those GBKFIT always has (e.g. optional
    # packages), each with how to install it: without them it can be
    # described, but not made (see missing_modules)
    requires: ClassVar[Mapping[str, str]] = {}

    @classmethod
    def load(cls, info: dict[str, Any]) -> Self:
        """
        Load an object from its configuration.

        By default, the options are the parameters of one of its
        config_constructors (see constructor_name), each in the form
        of its annotation, objects of other classes included (e.g. the
        PSF of an Instrument; see parse_options_for_callable). A class
        overrides it only for options in other forms (e.g. the tables of
        a PSF that varies) or loaded with what its caller gives
        (e.g. the catalogue of lines of a light), and then calls it. The
        configuration is not changed.

        Parameters
        ----------
        info : dict
            The options.

        Returns
        -------
        Self
            The object.
        """
        # The values of options import this module
        from .values import parse_options_for_callable
        func, make = constructor_of(cls, info)
        return make(**parse_options_for_callable(info, func))

    @classmethod
    def schema(cls) -> dict[str, Any]:
        """
        Return the JSON Schema (2020-12) of the configurations of the
        class.

        Those of the base of a family (e.g. PSF) are those of any of its
        members, with their type, as the parser of the family reads
        them; those of another class (e.g. PSFGauss, or Galaxy) are its
        own options, as its load reads them.

        Returns
        -------
        dict
            The schema.

        Raises
        ------
        TypeError
            If the class has no configurations (an abstract class that
            is the base of no family).

        Examples
        --------
        >>> import jsonschema
        >>> from gbkfit.instrument import PSF, PSFGauss
        >>> jsonschema.validate(
        ...     dict(type='gauss', sigma=0.6), PSF.schema())
        >>> jsonschema.validate(dict(sigma=0.6), PSFGauss.schema())
        """
        # The schema imports this module
        from .schema import class_schema
        return class_schema(cls)

    @abc.abstractmethod
    def dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """
        Dump the object to its configuration.

        Parameters
        ----------
        *args, **kwargs
            Those of the class (e.g. where to write its files).

        Returns
        -------
        dict
            The options.
        """


class TypedSerializable(Serializable, abc.ABC):
    """
    A serializable object of one of several classes, chosen by the type
    in its configuration (see TypedParser), and named for people by the
    title of its type.
    """

    @staticmethod
    @abc.abstractmethod
    def type() -> str:
        """
        Return the type of the class in configurations.

        Returns
        -------
        str
            The type (e.g. 'thick_disk').
        """

    @staticmethod
    @abc.abstractmethod
    def type_title() -> str:
        """
        Return the name of the type for people: a few words in sentence
        case, unique in its family (e.g. 'Thick disk',
        'Generalised Gaussian'). Unlike the type, it is never parsed,
        and can change.

        Returns
        -------
        str
            The title.
        """


def constructor_name(
        cls: type[Serializable], info: Mapping[str, Any]
) -> str:
    """
    Return the name of the constructor of a class (one of its
    config_constructors) whose options a configuration has: the one
    whose own options (those the others do not have) it has, or, if it
    has none of those, the one without own options (whose options the
    others all have, e.g. DatasetRegionMoments.from_files).

    Parameters
    ----------
    cls : type
        The class.
    info : Mapping
        The options.

    Returns
    -------
    str
        The name of the constructor.

    Raises
    ------
    ConfigError
        If the configuration has the own options of none or of several
        of the constructors.
    """
    names = cls.config_constructors
    if len(names) == 1:
        return names[0]
    own = constructor_own_options(cls)
    given = [name for name in names if own[name] & set(info)]
    default = [name for name in names if not own[name]]
    if len(given) == 1 or (not given and len(default) == 1):
        return (given or default)[0]
    forms = '; or '.join(quoted_names(own[name]) for name in names)
    if given:
        mixed = quoted_names(set(info) & set().union(*own.values()))
        has = f"those of several: {mixed}"
    else:
        has = "none of them"
    raise ConfigError(
        f"give the options of one of its forms, which have {forms}; it has "
        f"{has}")


def constructor_own_options(cls: type[Serializable]) -> dict[str, set[str]]:
    """
    Return the own options of each of the config_constructors of a
    class: those that the others do not have (see constructor_name).

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    dict of str to set of str
        The own options of each constructor, by its name.
    """
    names = cls.config_constructors
    params = {
        name: set(funcutils.parameter_names(
            constructor_function(cls, name)).all)
        for name in names}
    return {
        name: params[name].difference(
            *(params[other] for other in names if other != name))
        for name in names}


def constructor_of(
        cls: type[Serializable], info: Mapping[str, Any]
) -> tuple[Callable, Callable]:
    """
    Return the constructor of a class whose options a configuration has
    (see constructor_name): the function of its parameters (__init__,
    or a named constructor), and the callable that makes the object (the
    class, or the named constructor).

    Parameters
    ----------
    cls : type
        The class.
    info : Mapping
        The options of the configuration.

    Returns
    -------
    tuple of Callable
        The function of the parameters, and the callable.

    Raises
    ------
    ConfigError
        If the configuration has the own options of none or of several
        of the constructors.
    """
    name = constructor_name(cls, info)
    func = constructor_function(cls, name)
    return func, cls if name == '__init__' else func


def option_names(cls: type[Serializable]) -> set[str]:
    """
    Return the names of the options of the configurations of a class:
    the parameters of its config_constructors and its config_options.

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    set of str
        The names.
    """
    names = set(cls.config_options)
    for name in cls.config_constructors:
        names.update(funcutils.parameter_names(
            constructor_function(cls, name)).all)
    return names


def option_titles(cls: type) -> dict[str, str]:
    """
    Return the titles of the options of a class for people, by option:
    its config_titles and those of its bases, its own over theirs
    (e.g. 'Shells' for the rnodes of a cone, over the 'Rings' of
    components of nodes). A record (see is_record) has them as a class
    attribute too.

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    dict of str to str
        The title of each option that has one, by option.
    """
    return _merged(cls, 'config_titles')


def option_unset(cls: type) -> dict[str, str]:
    """
    Return what a class does without each of its options, for people, by
    option: its config_unset and those of its bases, its own over theirs
    (see Serializable.config_unset).

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    dict of str to str
        What it does without each option that says so, by option.
    """
    return _merged(cls, 'config_unset')


def start_config(cls: type[Serializable]) -> dict[str, Any]:
    """
    Return the configuration that a new object of a class starts with:
    its type, of a member of a family (see TypedSerializable), and its
    config_start and those of its bases that it takes, its own over
    theirs, but those of None (see Serializable.config_start). It loads,
    unless the class requires options that only a configuration can give
    (e.g. a file).

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    dict
        The options.
    """
    start = {'type': cls.type()} if issubclass(cls, TypedSerializable) else {}
    options = option_names(cls)
    return start | copy.deepcopy({
        key: value for key, value in _merged(cls, 'config_start').items()
        if key in options and value is not None})


def missing_modules(cls: type[Serializable]) -> dict[str, str]:
    """
    Return the modules that a class needs (see Serializable.requires)
    and that are not installed, each with how to install it.

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    dict
        How to install each missing module, by its name.
    """
    return {
        module: how for module, how in cls.requires.items()
        if not _is_installed(module)}


def describe_typed_class(
        cls: type[TypedSerializable],
        label: str | None = None
) -> str:
    """
    Return the description of a typed class, for messages.

    Parameters
    ----------
    cls : type
        The class.
    label : str, optional
        What the class is (e.g. 'psf').

    Returns
    -------
    str
        The description (e.g. 'psf gauss (class=PSFGauss)').
    """
    text = f'{cls.type()} (class={cls.__qualname__})'
    return f'{label} {text}' if label else text


def constructor_function(cls: type, name: str) -> Callable:
    """
    Return the function of the parameters of a constructor of a class.
    """
    return cls.__init__ if name == '__init__' else getattr(cls, name)


def _merged(cls: type, attribute: str) -> dict[str, Any]:
    """
    Return the dicts of an attribute of a class and of its bases,
    merged, its own over theirs.
    """
    merged: dict[str, Any] = {}
    for owner in reversed(cls.__mro__):
        merged |= vars(owner).get(attribute, {})
    return merged


def _is_installed(module: str) -> bool:
    """Return whether a module can be found, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        # A missing package of the module
        return False
