"""
The loaders and dumpers of configurations: of one object, or of a list
of objects, of a class (BasicParser) or of one of several, chosen by
their type (TypedParser).
"""

import abc
from collections.abc import Sequence
from typing import Any, TypeAlias

from gbkfit.utils import iterutils
from .errors import ConfigError, config_path, quoted_names, value_text
from .families import register_family
from .problems import describe_unknown
from .serializable import Serializable, TypedSerializable, missing_modules


__all__ = [
    'BasicParser',
    'Parser',
    'TypedParser'
]


# The subclasses that a typed parser registers: one, a list, or none
_Classes: TypeAlias = (
    type[TypedSerializable] | list[type[TypedSerializable]] | None)


class Parser(abc.ABC):
    """
    The loader and dumper of the configurations of the objects of a
    class.

    A configuration is a dict, which describes one object, or a list of
    dicts, which describes a list of objects. A null configuration
    describes no object (None).

    Parameters
    ----------
    cls : type
        The class.
    """

    def __init__(self, cls: type[Serializable]):
        self._cls = cls

    def cls(self) -> type[Serializable]:
        """Return the class of the parser."""
        return self._cls

    def cls_name(self) -> str:
        """Return the name of the class of the parser."""
        return self.cls().__qualname__

    def load(
            self,
            x: dict[str, Any] | Sequence[dict[str, Any] | None] | None,
            *args: Any,
            **kwargs: Any
    ) -> Any:
        """
        Load an object, or a list of objects, from its configuration.

        The configuration is not changed: its dicts and lists are
        copied, its other values (e.g. arrays) are not. It holds plain
        values (see plain_values; e.g. not those read in round trips,
        whose anchored booleans are integers).

        Parameters
        ----------
        x : dict or list of dict or None
            The configuration.
        *args, **kwargs
            Passed to the load of the class; for a list, sequences with
            a value for each item.

        Returns
        -------
        Any
            The object, or the list of objects.

        Raises
        ------
        ConfigError
            If the configuration has an error.
        ValueError
            If, for a list, args or kwargs are not sequences of a value
            for each item.
        """
        if iterutils.is_sequence(x):
            return self.load_many(x, *args, **kwargs)
        return self.load_one(x, *args, **kwargs)

    def load_one(
            self,
            x: dict[str, Any] | None,
            *args: Any,
            **kwargs: Any
    ) -> Any:
        """
        Load an object from its configuration (see load).

        Parameters
        ----------
        x : dict or None
            The configuration.
        *args, **kwargs
            Passed to the load of the class.

        Returns
        -------
        Any
            The object, or None of a null configuration.
        """
        return self._load_item(x, None, *args, **kwargs)

    def load_many(
            self,
            x: Sequence[dict[str, Any] | None],
            *args: Any,
            **kwargs: Any
    ) -> list[Any]:
        """
        Load a list of objects from their configurations (see load).

        Parameters
        ----------
        x : list of dict or None
            The configurations.
        *args, **kwargs
            Sequences with a value for each item, passed to the load of
            the class.

        Returns
        -------
        list
            The objects.
        """
        args_list, kwargs_list = _per_item(len(x), args, kwargs)
        return [
            self._load_item(item, i, *item_args, **item_kwargs)
            for i, (item, item_args, item_kwargs)
            in enumerate(zip(x, args_list, kwargs_list))]

    def dump(
            self,
            x: Serializable | Sequence[Serializable] | None,
            *args: Any,
            **kwargs: Any
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """
        Dump an object, or a list of objects, to its configuration.

        Parameters
        ----------
        x : Serializable or list of Serializable or None
            The object, or the list of objects.
        *args, **kwargs
            Passed to the dump of the class; for a list, sequences with
            a value for each item.

        Returns
        -------
        dict or list of dict or None
            The configuration.

        Raises
        ------
        ValueError
            If, for a list, args or kwargs are not sequences of a value
            for each item.
        """
        if iterutils.is_sequence(x):
            return self.dump_many(x, *args, **kwargs)
        return self.dump_one(x, *args, **kwargs)

    def dump_one(
            self,
            x: Serializable | None,
            *args: Any,
            **kwargs: Any
    ) -> dict[str, Any] | None:
        """
        Dump an object to its configuration (see dump).

        Parameters
        ----------
        x : Serializable or None
            The object.
        *args, **kwargs
            Passed to the dump of the class.

        Returns
        -------
        dict or None
            The configuration, or None of no object.
        """
        return None if x is None else self._dump_object(x, *args, **kwargs)

    def dump_many(
            self,
            x: Sequence[Serializable],
            *args: Any,
            **kwargs: Any
    ) -> list[dict[str, Any] | None]:
        """
        Dump a list of objects to their configurations (see dump).

        Parameters
        ----------
        x : list of Serializable
            The objects.
        *args, **kwargs
            Sequences with a value for each item, passed to the dump of
            the class.

        Returns
        -------
        list of (dict or None)
            The configurations.
        """
        args_list, kwargs_list = _per_item(len(x), args, kwargs)
        return [
            self.dump_one(item, *item_args, **item_kwargs)
            for item, item_args, item_kwargs in zip(x, args_list, kwargs_list)]

    def _load_item(
            self,
            x: object,
            index: int | None,
            *args: Any,
            **kwargs: Any
    ) -> Any:
        """
        Load an object from its configuration, an item of a list at an
        index (None of one alone), at its path.
        """
        # A copy: the loads take the options out of their configurations
        x = _copied(x)
        with config_path(*([] if index is None else [index])):
            if not isinstance(x, dict | None):
                raise ConfigError(
                    f"must be a dictionary of options; it is {value_text(x)}")
            if x is None:
                return None
            return self._load_object(x, *args, **kwargs)

    @abc.abstractmethod
    def _load_object(
            self,
            x: dict[str, Any],
            *args: Any,
            **kwargs: Any
    ) -> Serializable:
        """Load an object from its configuration, a copy of it."""

    @abc.abstractmethod
    def _dump_object(
            self,
            x: Serializable,
            *args: Any,
            **kwargs: Any
    ) -> dict[str, Any]:
        """Dump an object to its configuration."""


class BasicParser(Parser):
    """
    The parser of a class with one form of configuration.
    """

    def _load_object(
            self,
            x: dict[str, Any],
            *args: Any,
            **kwargs: Any
    ) -> Serializable:
        return self.cls().load(x, *args, **kwargs)

    def _dump_object(
            self,
            x: Serializable,
            *args: Any,
            **kwargs: Any
    ) -> dict[str, Any]:
        return x.dump(*args, **kwargs)


class TypedParser(Parser):
    """
    The parser of a class whose configurations choose one of its
    subclasses by their type (the option 'type').

    Subclasses that need modules GBKFIT does not always have
    (see Serializable.requires) are registered as the others, and their
    options can be read without them; asking for one whose modules are
    missing says what to install.

    Parameters
    ----------
    cls : type
        The class.
    classes : type or list of type, optional
        The subclasses to register (see register).
    family : str, optional
        The name of the family of the class, which the parser registers
        (e.g. 'psf'; see families).
    family_title : str, optional
        The name of the family for people, in sentence case (e.g.
        'PSF', 'Lens piece'); given with family.

    Raises
    ------
    TypeError
        If family is given without family_title, or the other way.
    """

    def __init__(
            self,
            cls: type[TypedSerializable],
            classes: _Classes = None,
            *,
            family: str | None = None,
            family_title: str | None = None
    ):
        if (family is None) != (family_title is None):
            raise TypeError("a family is given with its title")
        super().__init__(cls)
        self._classes: dict[str, type[TypedSerializable]] = {}
        self._family_title = family_title
        self.register(classes)
        if family is not None:
            register_family(family, self)

    def family_title(self) -> str | None:
        """Return the name for people of its family, if it names one."""
        return self._family_title

    def register(self, classes: _Classes) -> None:
        """
        Register subclasses, each for its type.

        Parameters
        ----------
        classes : type or list of type or None
            The subclasses.

        Raises
        ------
        RuntimeError
            If a class is not a subclass, or its type is registered.
        """
        for cls in iterutils.listify(classes):
            if not issubclass(cls, self.cls()):
                raise RuntimeError(
                    f"{self.cls_name()} parser could not register "
                    f"{cls.__qualname__}; it is not a subclass of "
                    f"{self.cls_name()}")
            if cls.type() in self._classes:
                raise RuntimeError(
                    f"{self.cls_name()} parser could not register "
                    f"{cls.__qualname__} (type '{cls.type()}'); a class of "
                    f"the same type is already registered")
            self._classes[cls.type()] = cls

    def types(self) -> list[str]:
        """
        Return all the registered types, those of classes whose modules
        are missing included (see Serializable.requires).
        """
        return sorted(self._classes)

    def registered_class(self, type_: str) -> type[TypedSerializable]:
        """
        Return the class registered for a type.

        Parameters
        ----------
        type_ : str
            The type.

        Returns
        -------
        type
            The class.

        Raises
        ------
        ConfigError
            If no class is registered for the type, or the modules it
            needs are missing (see Serializable.requires).
        """
        if not isinstance(type_, str) or type_ not in self._classes:
            raise ConfigError(
                f"unknown type {describe_unknown([type_], self.types())}; "
                f"the types are: {quoted_names(self.types())}")
        cls = self._classes[type_]
        if missing := missing_modules(cls):
            how = '; '.join(dict.fromkeys(missing.values()))
            raise ConfigError(
                f"type '{type_}' needs {quoted_names(missing)}: {how}")
        return cls

    def registered_classes(self) -> dict[str, type[TypedSerializable]]:
        """
        Return the registered classes, those whose modules are missing
        included (see Serializable.requires).

        Returns
        -------
        dict of str to type
            The class registered for each type.
        """
        return dict(self._classes)

    def _load_object(
            self,
            x: dict[str, Any],
            *args: Any,
            **kwargs: Any
    ) -> TypedSerializable:
        type_ = x.pop('type', None)
        if type_ is None:
            raise ConfigError(
                f"required; the types are: {quoted_names(self.types())}",
                ['type'])
        with config_path('type'):
            cls = self.registered_class(type_)
        with config_path(context=type_):
            return cls.load(x, *args, **kwargs)

    def _dump_object(
            self,
            x: Serializable,
            *args: Any,
            **kwargs: Any
    ) -> dict[str, Any]:
        """Dump an object to its configuration, with its type."""
        if not isinstance(x, TypedSerializable):
            raise TypeError(
                f"{self.cls_name()} parser dumps typed objects; {x!r} is "
                f"not one")
        return dict(type=x.type()) | x.dump(*args, **kwargs)


def _copied(x: Any) -> Any:
    """
    Return a copy of the dicts, lists and tuples of a configuration,
    with its other values as they are (e.g. objects or arrays given in
    Python).
    """
    if isinstance(x, Serializable):
        return x
    if isinstance(x, dict):
        return {key: _copied(value) for key, value in x.items()}
    if isinstance(x, list) or type(x) is tuple:
        items = [_copied(item) for item in x]
        return items if isinstance(x, list) else tuple(items)
    return x


def _per_item(
        length: int,
        args: tuple[Any, ...],
        kwargs: dict[str, Any]
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """
    Split the arguments of a list of items into those of each item: each
    argument a sequence of a value for each item, or None (None for
    each).
    """
    def values(value: Sequence[Any] | None, name: str) -> Sequence[Any]:
        if value is None:
            return [None] * length
        if not iterutils.is_sequence(value) or len(value) != length:
            raise ValueError(
                f"{name} must be a sequence of a value for each of the "
                f"{length} items; it is {value_text(value)}")
        return value
    args_list: list[list[Any]] = [[] for _ in range(length)]
    for i, arg in enumerate(args):
        for j, value in enumerate(values(arg, f"args[{i}]")):
            args_list[j].append(value)
    kwargs_list: list[dict[str, Any]] = [{} for _ in range(length)]
    for key, arg in kwargs.items():
        for j, value in enumerate(values(arg, f"kwargs['{key}']")):
            kwargs_list[j][key] = value
    return args_list, kwargs_list
