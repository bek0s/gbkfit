// A galaxy being built: its options (its block, galaxies/<name>) and the
// properties of its parameters (the params block of the same name,
// params/<name>), edited together as one draft with a history (undo and
// redo; the moves of a slider are one step), described by the library as
// they change (its parameters and problems), and saved together.
//
// The names and sizes of the parameters follow the options (see
// params.transition): as each description of a new state of the options
// comes, the properties are carried over to it from the last one (renamed
// where an edit moved what owns them, e.g. a trait removed before
// others; resampled to a new number of rings; those of parameters gone,
// removed). The step of history of the edit is updated in place.
import { useDebouncedValue } from '@mantine/hooks';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ringRadii, withOpacitiesInStep } from '@/entities/galaxy/components';
import { getAt, isObject, type Defs, type Options, type Path } from '@/entities/library/schema';
import {
  lackingOf,
  transition,
  withDefaults,
  withPartsBefore,
  type OwnerMap,
  type Param,
  type Properties,
} from '@/entities/parameter/params';
import { useSaveBlocks } from '@/features/drafts/useSaveBlocks';
import {
  useBlockPath,
  useGalaxyParameters,
  useOptionalPiece,
  usePiece,
  useProject,
  useSchema,
} from '@/shared/api/queries';
import { hasError } from '@/shared/lib/problems';
import { isSame } from '@/shared/lib/same';
import { useLast } from '@/shared/lib/useLast';

interface State {
  options: Options;
  properties: Properties;
}

// A state that the library has described: its parameters, and the length
// (kpc) of an arcsec at it, if its distance has no parameters (e.g. from
// its redshift)
export interface DescribedState extends State {
  params: Param[];
  kpcPerArcsec: number | null;
}

// How an edit is made: the map of what it moved (for the properties of
// the parameters; see params.transition), and a key that makes the edits
// of one gesture one step of history (e.g. the moves of a slider)
export interface EditHow {
  moved?: OwnerMap;
  gesture?: string;
}

const HISTORY = 200;

// (the same gesture within this long is one step)
const GESTURE_MS = 1200;

// The map of what several edits moved, in turn
function movedBy(moves: OwnerMap[]): OwnerMap | null {
  return moves.length
    ? (owner) =>
        moves.reduce<Path | null>((path, move) => (path === null ? null : move(path)), owner)
    : null;
}

export function useGalaxyDraft(project: string, name: string) {
  const galaxyPath = useBlockPath(project, 'galaxies', name);
  const paramsPath = useBlockPath(project, 'params', name);
  const galaxyPiece = usePiece(galaxyPath);
  // (its params block, if the project has one; made as it is saved)
  const paramsBlocks = useProject(project).data?.pieces.params;
  const paramsPiece = useOptionalPiece(paramsPath, paramsBlocks && paramsBlocks.includes(name));
  const schema = useSchema();

  const savedOptions = isObject(galaxyPiece.data) ? galaxyPiece.data : undefined;
  // (a params block that is not there yet: none, made as it is saved)
  const paramsBlock = isObject(paramsPiece.data) ? paramsPiece.data : undefined;
  const savedProperties = useMemo(
    () => (isObject(paramsBlock?.properties) ? (paramsBlock.properties as Properties) : {}),
    [paramsBlock],
  );
  // (not of a params block that cannot be read: its values are not the
  // defaults)
  const loaded = savedOptions !== undefined && !paramsPiece.isPending && !paramsPiece.error;

  // The history: the states before, the one shown (null: as saved), and
  // those undone
  const [history, setHistory] = useState<{ past: State[]; present: State | null; future: State[] }>(
    { past: [], present: null, future: [] },
  );
  const saved = useMemo<State | undefined>(
    () => (savedOptions ? { options: savedOptions, properties: savedProperties } : undefined),
    [savedOptions, savedProperties],
  );
  const state = history.present ?? saved;

  // (the last gesture: its key and when)
  const gesture = useRef<{ key: string; at: number } | null>(null);
  // (what the edits since the last description moved, in turn; and the
  // options of a state come back from history (undone, redone, reverted),
  // whose properties are in step with them already: their description is
  // taken in as it is)
  const pending = useRef<OwnerMap[]>([]);
  const restored = useRef<string | null>(null);
  const restore = (next: State) => {
    pending.current = [];
    restored.current = JSON.stringify(next.options);
    return next;
  };

  const edit = useCallback(
    (change: (state: State) => State, how: EditHow = {}) => {
      if (!saved) return;
      const now = Date.now();
      const same =
        how.gesture !== undefined &&
        gesture.current?.key === how.gesture &&
        now - gesture.current.at < GESTURE_MS;
      gesture.current = how.gesture === undefined ? null : { key: how.gesture, at: now };
      if (how.moved) pending.current = [...pending.current, how.moved];
      setHistory(({ past, present }) => {
        const current = present ?? saved;
        const next = change(current);
        const options = withOpacitiesInStep(next.options);
        const stepped = { options, properties: next.properties };
        if (same) return { past, present: stepped, future: [] };
        return { past: [...past, current].slice(-HISTORY), present: stepped, future: [] };
      });
    },
    [saved],
  );

  const undo = useCallback(() => {
    if (!saved) return;
    gesture.current = null;
    setHistory(({ past, present, future }) =>
      past.length === 0
        ? { past, present, future }
        : {
            past: past.slice(0, -1),
            present: restore(past[past.length - 1]),
            future: [present ?? saved, ...future],
          },
    );
  }, [saved]);

  const redo = useCallback(() => {
    if (!saved) return;
    gesture.current = null;
    setHistory(({ past, present, future }) =>
      future.length === 0
        ? { past, present, future }
        : {
            past: [...past, present ?? saved],
            present: restore(future[0]),
            future: future.slice(1),
          },
    );
  }, [saved]);

  // The description of the options, as they settle (the last stays while
  // the next comes)
  const [settled] = useDebouncedValue(state?.options, 200);
  const description = useGalaxyParameters(project, settled);
  const fresh = description.isSuccess && !description.isPlaceholderData;
  const params = useMemo(() => description.data?.parameters ?? [], [description.data]);
  const problems = description.data?.problems ?? [];
  // (valid: the library made the galaxy as a whole; it has parameters, or
  // no components to have them)
  const whole = description.data?.whole ?? true;
  const made = whole && (params.length > 0 || !hasError(problems));
  const valid = fresh && made;
  // The last valid description that has been taken in: the options it is
  // of (their text, and them), and what it says of them. As each new one
  // comes, the properties are carried over to it (see the head).
  const [described, setDescribed] = useState<{
    key: string;
    options: Options;
    params: Param[];
    kpcPerArcsec: number | null;
  } | null>(null);
  useEffect(() => {
    if (!valid || settled === undefined || state === undefined) return;
    // (the description of the options shown, not of those before)
    const key = JSON.stringify(settled);
    if (key !== JSON.stringify(state.options) || key === described?.key) return;
    const moves = pending.current;
    pending.current = [];
    const back = restored.current === key;
    if (back) restored.current = null;
    setDescribed({
      key,
      options: settled,
      params,
      kpcPerArcsec: description.data?.kpc_per_arcsec ?? null,
    });
    if (described === null || back) return;
    const moved = movedBy(moves);
    const radii = (options: Options) => (component: number) =>
      ringRadii(getAt(options, ['components', component, 'rnodes']));
    const properties = transition(state.properties, described.params, params, moved, {
      before: radii(described.options),
      after: radii(settled),
    });
    if (JSON.stringify(properties) !== JSON.stringify(state.properties))
      setHistory((h) => ({ ...h, present: { options: state.options, properties } }));
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- once per description, or state shown
  }, [description.data, valid, state]);

  // The state to draw: the one shown once the library has described it
  // (its properties are in step with its options then), the last before
  // while it has not (just after an edit of the options) or cannot
  const current = useMemo<DescribedState | undefined>(
    () =>
      state && described?.key === JSON.stringify(state.options)
        ? { ...state, params: described.params, kpcPerArcsec: described.kpcPerArcsec }
        : undefined,
    [state, described],
  );
  const drawn = useLast(current);
  // (of a galaxy not made as a whole, shown while it is as it is: the
  // parameters of its parts made on their own, and of the others as they
  // were; the properties are not carried over to them, so that those of a
  // part with a problem stay as they are, for when it has none)
  const partial = useMemo(() => {
    if (
      !fresh ||
      whole ||
      settled === undefined ||
      JSON.stringify(settled) !== JSON.stringify(state?.options)
    )
      return null;
    return withPartsBefore(described?.params ?? [], params, movedBy(pending.current), settled);
  }, [params, whole, fresh, settled, state, described]);

  // (a value for each parameter is saved, as its box shows it: a galaxy
  // whose file lacks some is not as saved, though not edited)
  const properties = useMemo(
    () => (current ? withDefaults(current.properties, current.params) : state?.properties),
    [current, state],
  );
  const paramsDirty = !isSame(properties, saved?.properties);
  const dirty =
    state !== undefined &&
    saved !== undefined &&
    (paramsDirty || !isSame(state.options, saved.options));

  const saving = useSaveBlocks(
    project,
    [
      { folder: 'galaxies', name, saved: savedOptions },
      { folder: 'params', name, saved: paramsBlock },
    ],
    history.present !== null,
  );
  const save = async () => {
    if (!dirty) return;
    if (
      !(await saving.save([
        state.options,
        paramsDirty ? { ...paramsBlock, properties } : paramsBlock,
      ]))
    )
      return;
    // (as saved now, unless edited since; the history stays, to undo
    // past the save)
    setHistory((h) => (h.present === state ? { ...h, present: null } : h));
  };

  // (a step of the history, undone like any other)
  const revert = useCallback(() => {
    if (!saved) return;
    gesture.current = null;
    restore(saved);
    setHistory(({ past, present, future }) =>
      present === null
        ? { past, present, future }
        : { past: [...past, present].slice(-HISTORY), present: null, future: [] },
    );
  }, [saved]);

  return {
    loaded,
    error: (galaxyPiece.error ?? paramsPiece.error ?? schema.error) as Error | null,
    state,
    // The state as saved (its properties: what Changed compares with)
    saved,
    edit,
    undo,
    redo,
    canUndo: history.past.length > 0,
    canRedo: history.future.length > 0,
    dirty,
    lacking:
      history.present === null && current ? lackingOf(current.properties, current.params) : 0,
    // Whether it has edits not saved
    edited: dirty && history.present !== null,
    save,
    revert,
    saving: saving.isPending,
    saveError: saving.error,
    defs: schema.data?.$defs as Defs | undefined,
    drawn,
    // Whether the library cannot make the galaxy as it is (and as it was
    // until now, while its description comes)
    failing: current === undefined && (!made || description.isError),
    // The description: the parameters (of the last valid one, with those
    // of the parts made on their own of the options shown), the problems (of the
    // options shown), and whether it is of them
    params: partial ?? described?.params ?? [],
    // Whether the library has not described the galaxy yet at all
    isReading: description.isPending,
    problems: fresh ? problems : [],
    // The length (kpc) of an arcsec at the galaxy, if its distance has
    // no parameters (e.g. from its redshift), as the library gives it
    kpcPerArcsec: description.data?.kpc_per_arcsec ?? null,
    // The indices of its components that its mass moves (null: not
    // known, of a galaxy not made as a whole, or not yet)
    movedByMass: valid ? (description.data?.moved_by_mass ?? null) : null,
    // (a description that failed: e.g. the server could not be reached)
    describeError: description.error as Error | null,
  };
}

export type GalaxyDraft = ReturnType<typeof useGalaxyDraft>;
