"""
The migration of configurations: the versions of their format, the
chain of the rules of the versions after theirs, and the rewriting of
files and of projects.
"""

import contextlib
import copy
import os
import secrets
import shutil
from collections.abc import (
    Collection, Generator, Mapping, MutableMapping, Sequence)
from typing import Any, TextIO

import ruamel.yaml
from ruamel.yaml.comments import CommentedMap

from gbkfit.config import FORMAT_VERSION, ConfigError, config_text, config_yaml
import gbkfit.project
from gbkfit.utils.iterutils import listify
from . import (
    v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16,
    v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31,
    v32)
from .data_options import give_data_options
from .rules import (
    Change, DataOptions, PiecesView, Rule, ViewedPiece, insert_first, like)


__all__ = [
    'RULES',
    'migrate',
    'migrate_file',
    'migrate_project'
]


# The sections and options of configurations whose items are pieces of
# projects (see gbkfit.project.piece_folder)
_SECTIONS = gbkfit.project.piece_sections()

# The sections of setups whose pieces the rules see with them, as they
# were (rules that rename parameters take the galaxies and the
# observations that the parameters are of: see _setup_view), with those
# inline in the setups among the pieces of the project
_VIEWED = ('galaxies', 'observations')

# The sections of setups whose pieces that they name the rules see in
# them, as they were: those of _VIEWED, and the lenses (rules that add
# parameters of the galaxies whose masses lenses are take them;
# see _setup_view). Rules add pieces of lenses (e.g. those of the
# foregrounds of observations, version 15), which the copies of those
# inline would hide among the pieces of the project
_NAMED = (*_VIEWED, 'lenses')


# The rules of all the versions, in order (see Rule)
RULES: tuple[Rule, ...] = (
    *v2.RULES, *v3.RULES, *v4.RULES, *v5.RULES, *v6.RULES, *v7.RULES,
    *v8.RULES, *v9.RULES, *v10.RULES, *v11.RULES, *v12.RULES,
    *v13.RULES,
    *v14.RULES, *v15.RULES, *v16.RULES, *v17.RULES, *v18.RULES,
    *v19.RULES, *v20.RULES, *v21.RULES, *v22.RULES, *v23.RULES,
    *v24.RULES, *v25.RULES, *v26.RULES, *v27.RULES,
    *v28.RULES, *v29.RULES, *v30.RULES, *v31.RULES, *v32.RULES)


def migrate(
        config: MutableMapping[str, Any], from_version: int | None = None
) -> list[Change]:
    """
    Rewrite a configuration of an older version of the format in the
    current one, in place (see Rule.rewrite), with its section 'version'
    set to the current version.

    Parameters
    ----------
    config : MutableMapping
        The configuration.
    from_version : int, optional
        The version of its format, if it has no section 'version' (those
        of before version 3 had none): 1, before 2026-10-25; 2, before
        2026-10-28.

    Returns
    -------
    list of Change
        The changes, in order; none if it is of the current version.

    Raises
    ------
    ConfigError
        If its version is not given, is not one of the format, or is
        newer than the current one, or from_version is not its version.
    """
    version = _version(config.get('version'), from_version)
    if version == FORMAT_VERSION:
        return []
    changes = _rewrite(config, version)
    insert_first(config, 'version', FORMAT_VERSION)
    return changes + [Change(['version'], f"{version} -> {FORMAT_VERSION}")]


def migrate_file(
        path: str, output: str | None = None, from_version: int | None = None
) -> list[Change]:
    """
    Rewrite a configuration file (YAML or JSON) of an older version of
    the format in the current one, keeping the comments of YAML
    (see migrate).

    Parameters
    ----------
    path : str
        The file.
    output : str, optional
        The file to write; by default the file itself, if it changes.
    from_version : int, optional
        The version of its format, if it has no section 'version'
        (see migrate).

    Returns
    -------
    list of Change
        The changes, in order.

    Raises
    ------
    OSError
        If the file cannot be read.
    ConfigError
        If it is not YAML, or its version is not valid (see migrate).
    """
    config = _read(path)
    if not isinstance(config, MutableMapping):
        raise ConfigError(f"{path} is not a configuration (a dictionary)")
    changes = migrate(config, from_version)
    if output is not None or changes:
        _write(output or path, config)
    return changes


def migrate_project(path: str) -> dict[str, list[Change]]:
    """
    Rewrite the pieces and the setups of a project of an older version
    of the format in the current one, in place, and mark it of the
    current version (see gbkfit.config.FORMAT_VERSION).

    The pieces are migrated together, as one configuration with all of
    them (so that a rule can change a piece of observations and one of
    parameters, as one; see PiecesView); each setup is migrated alone,
    with copies of the galaxy and observation pieces it names. The
    pieces that rules add to the pieces of a section (e.g. the lens that
    the lenses of observation pieces become) are new pieces, in files of
    their names (their option name). The marker of the project gives
    their version; they have no section 'version'. Nothing is written
    until all are rewritten: a rule that refuses a setup leaves the
    project as it was. Then the work that rules leave to the end is
    done, by the current code on the pieces of the current version: the
    observation pieces take the options of their data (see DataOptions;
    one whose data cannot be read is left as it is, with a warning).

    Parameters
    ----------
    path : str
        The folder of the project.

    Returns
    -------
    dict of str to list of Change
        The changes of each file that changed (by its path in the folder
        of the project), with their paths in the piece or the setup;
        none for a project of the current version.

    Raises
    ------
    ValueError
        If the folder is not a project of a version that this one reads.
    OSError
        If a piece or a setup cannot be read.
    ConfigError
        If a piece or a setup is not YAML.
    """
    project = gbkfit.project.open(path)
    version = project.version()
    if version == FORMAT_VERSION:
        return {}
    # The pieces of each section, and their files
    files = {
        section: _files(project, gbkfit.project.piece_folder(section))
        for section in _SECTIONS}
    pieces = {
        section: [_read(file) for file in files[section].values()]
        for section in _SECTIONS}
    setups = {
        file: _read(file) for file in _files(project, 'setups').values()}
    # The galaxy, observation and lens pieces as they were, by name, for
    # the setups that name them (see _setup_view)
    originals = {
        section: dict(zip(files[section], copy.deepcopy(pieces[section])))
        for section in _NAMED}
    rewritten, changes, deferred = _rewrite_pieces(
        project, version, files, pieces, setups.values())
    for file, setup in setups.items():
        if isinstance(setup, MutableMapping):
            if found := _rewrite_setup(setup, version, originals):
                rewritten[file] = setup
                changes[file] = found
    # Written only once all are rewritten: a rule that refuses one
    # leaves the project as it was
    for file, config in rewritten.items():
        _write(file, config)
    _mark_current(project.path)
    for file, found in _give_data_options(project, deferred).items():
        changes.setdefault(file, []).extend(found)
    return {
        os.path.relpath(file, project.path): file_changes
        for file, file_changes in changes.items()}


def _files(project: gbkfit.project.Project, folder: str) -> dict[str, str]:
    """Return the files of a folder of a project, by the names in it."""
    return {
        name: project.piece_file(folder, name)
        for name in project.names(folder)}


def _rewrite_pieces(
        project: gbkfit.project.Project,
        version: int,
        files: Mapping[str, Mapping[str, str]],
        pieces: Mapping[str, list[Any]],
        setups: Collection[Any]
) -> tuple[dict[str, Any], dict[str, list[Change]], list[DataOptions]]:
    """
    Rewrite the pieces of a project (by section, and their files by
    section and name), together, in place. Return the pieces that
    changed, with those that the rules added, and their changes, both by
    file; and the work that the rules left to the end.
    """
    # With the galaxies and observations inline in the setups, whose
    # parameters the params pieces can have (rules that rename or add
    # parameters take the galaxies, the observations and the lenses they
    # are with: see _setup_view)
    inline = {
        section: [
            copy.deepcopy(item) for setup in setups
            for item in _listed(setup, section) if isinstance(item, Mapping)]
        for section in _VIEWED}
    together = PiecesView(
        pieces,
        names={section: list(found) for section, found in files.items()},
        **{section: pieces[section] + inline[section]
           for section in _VIEWED})
    rewritten: dict[str, Any] = {}
    changes: dict[str, list[Change]] = {}
    for change in _rewrite(together, version):
        section, index, *rest = change.path
        section_files = list(files[section].values())
        if index < len(section_files):
            file = section_files[index]
        elif section in _VIEWED:
            # Of a copy of an item of a setup
            continue
        else:
            # A piece that the rules added: a new file of its name
            file = project.piece_file(
                gbkfit.project.piece_folder(section),
                pieces[section][index]['name'])
        rewritten[file] = pieces[section][index]
        changes.setdefault(file, []).append(Change(rest, change.message))
    return rewritten, changes, together.deferred


def _rewrite_setup(
        setup: MutableMapping[str, Any],
        version: int,
        originals: Mapping[str, Mapping[str, Any]]
) -> list[Change]:
    """
    Rewrite a setup in place, with copies of the pieces it names as they
    were (originals, see _setup_view), and return its changes: not those
    of the copies.
    """
    view, named = _setup_view(setup, originals)
    changes = [
        change for change in _rewrite(view, version)
        if not (len(change.path) > 1 and change.path[0] in named
                and change.path[1] in named[change.path[0]])]
    if view is not setup:
        _write_back(setup, view, named)
    return changes


def _give_data_options(
        project: gbkfit.project.Project, deferred: Sequence[DataOptions]
) -> dict[str, list[Change]]:
    """
    Do the work that the rules left to the end, on the observation
    pieces of the current version, written once all is done. Return the
    changes, by file.
    """
    changes: dict[str, list[Change]] = {}
    filled = {}
    for work in deferred:
        file = project.piece_file('observations', work.observation)
        piece = _read(file)
        found = give_data_options(
            project, work.observation, piece, _current_dataset(work))
        changes.setdefault(file, []).extend(found)
        # A change at no path is to make by hand: the piece is as it was
        if any(change.path for change in found):
            filled[file] = piece
    for file, piece in filled.items():
        _write(file, piece)
    return changes


def _current_dataset(work: DataOptions) -> Any:
    """
    Return the dataset of the work that a rule left to the end
    (see DataOptions) in the current version: the name of a dataset
    piece (the pieces are of it), or a copy of one in place, rewritten
    by the rules after its version (as those of a setup).
    """
    if isinstance(work.dataset, str):
        return work.dataset
    config = dict(datasets=[copy.deepcopy(work.dataset)])
    _rewrite(config, work.version)
    return config['datasets'][0]


def _listed(config: Any, section: str) -> list[Any]:
    """Return the items of a section of a configuration, as a list."""
    if not isinstance(config, Mapping):
        return []
    return listify(config.get(section))


def _setup_view(
        setup: MutableMapping[str, Any],
        originals: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, set[int]]]:
    """
    Return a view of a setup with its galaxies, observations and lenses
    that name pieces (by name, or under a name of the setup: {name:
    <name>, use: <piece>}, see gbkfit.project.resolve) replaced by
    copies of the pieces as they were (originals, by section and name;
    see ViewedPiece; of those under a name of the setup, with that
    name), so that the rules that take what the setup takes of them know
    them (e.g. those that rename parameters; the rest is the setup
    itself, rewritten in place), and the positions of those items, by
    section (whose changes are those of the pieces, not of the setup).
    """
    named = {
        section: {
            i for i, item in enumerate(_listed(setup, section))
            if _used_piece(item) in originals[section]}
        for section in _NAMED}
    named = {section: found for section, found in named.items() if found}
    if not named:
        return setup, {}
    view = dict(setup)
    for section, found in named.items():
        view[section] = [
            _viewed(item, originals[section]) if i in found else item
            for i, item in enumerate(_listed(setup, section))]
    return view, named


def _used_piece(item: Any) -> str | None:
    """
    Return the name of the piece that an item of a section of a setup
    names (see _setup_view), if it names one.
    """
    if isinstance(item, Mapping) and isinstance(item.get('use'), str):
        return item['use']
    return item if isinstance(item, str) else None


def _viewed(
        item: str | Mapping[str, Any], originals: Mapping[str, Any]
) -> ViewedPiece:
    """
    Return a copy of the piece that an item of a section of a setup
    names as the setup sees it (see _setup_view): under the name that
    the setup gives it, if it gives one.
    """
    piece = _used_piece(item)
    content = copy.deepcopy(originals[piece])
    if isinstance(item, Mapping) and isinstance(content, MutableMapping):
        content['name'] = item.get('name')
    return ViewedPiece(piece, content)


def _write_back(
        setup: MutableMapping[str, Any],
        view: Mapping[str, Any],
        named: Mapping[str, set[int]]
) -> None:
    """
    Take into a setup, in place, what the rules rewrote in its view
    (see _setup_view): its options, and the items of its galaxies and
    observations but those that name pieces.
    """
    for key in [k for k in setup if k not in view]:
        del setup[key]
    for position, (key, value) in enumerate(view.items()):
        if key in named:
            continue
        # A piece that the rules named, as the setup sees it, by its
        # name: see ViewedPiece; other lists stay as they are, of their
        # style
        if isinstance(value, list) and any(
                isinstance(item, ViewedPiece) for item in value):
            value = like(value, [
                item.piece if isinstance(item, ViewedPiece) else item
                for item in value])
        # A new section where the rules put it, e.g. after another
        if key not in setup and isinstance(setup, CommentedMap):
            setup.insert(position, key, value)
        else:
            setup[key] = value
    for section, found in named.items():
        if isinstance(listed := setup[section], list):
            for i, item in enumerate(view[section]):
                if i not in found:
                    listed[i] = item


def _version(version: Any, from_version: int | None) -> int:
    """
    Return the version of the format of a configuration: its section
    'version', or else from_version (see migrate).

    Raises
    ------
    ConfigError
        If neither is given, the version is not one of the format or is
        newer than the current one, or they differ.
    """
    if version is None:
        if from_version is None:
            raise ConfigError(
                "the configuration has no version: give that of its format "
                "(1, before 2026-10-25; 2, before 2026-10-28)")
        version = from_version
    elif from_version is not None and from_version != version:
        raise ConfigError(
            f"the configuration is of version {version}; not "
            f"{from_version}", ['version'])
    if isinstance(version, bool) or version not in range(
            1, FORMAT_VERSION + 1):
        raise ConfigError(
            f"the versions of the format are 1 to {FORMAT_VERSION} (that "
            f"of this gbkfit); the configuration is of version "
            f"{version!r}", ['version'])
    return version


def _rewrite(
        config: MutableMapping[str, Any], version: int
) -> list[Change]:
    """
    Rewrite a configuration of a version in the current one, in place,
    by the rules of the versions after it.
    """
    return [
        change for rule in RULES if rule.version() > version
        for change in rule.rewrite(config)]


def _read(path: str) -> Any:
    """
    Read a configuration file (YAML or JSON), with its comments; raise
    ConfigError if it is neither (and its OSError if it cannot be read).
    """
    with open(path, encoding='utf-8') as f:
        try:
            return config_yaml().load(f)
        except ruamel.yaml.YAMLError as e:
            raise ConfigError(f"{path} is not YAML: {e}") from e


def _write(path: str, config: Any) -> None:
    """
    Write a configuration file: JSON if it ends with .json, else YAML.
    """
    with _replacing(path) as f:
        if path.endswith('.json'):
            f.write(config_text(config, 'json'))
        else:
            config_yaml().dump(config, f)


def _mark_current(path: str) -> None:
    """Mark a project of the current version of the format."""
    with _replacing(os.path.join(path, gbkfit.project.MARKER)) as f:
        f.write(config_text(dict(
            format=gbkfit.project.FORMAT, version=FORMAT_VERSION)))


@contextlib.contextmanager
def _replacing(path: str) -> Generator[TextIO]:
    """
    Write a file whole or not at all: into a new file next to it, which
    replaces it once written, so that an error or a crash meanwhile
    leaves the file as it was (a migration rewrites the files of users).
    """
    folder, name = os.path.split(os.path.abspath(path))
    # A new file of its own name, with the permissions of a new file:
    # os.open applies the umask of the process to them, which cannot be
    # read without setting it for every thread; a file replaced keeps
    # its own, below
    temp = os.path.join(folder, f'.{name}.{secrets.token_hex(8)}')
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, 'w') as f:
            yield f
        if os.path.exists(path):
            shutil.copymode(path, temp)
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise
