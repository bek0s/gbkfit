// The draft of a lens of the project: its options (the piece of the lens)
// and the properties of its parameters (the params block of the same name,
// params/<name>, by the names of the lens: e.g. sie_theta_e), edited as one
// and saved together, as a galaxy and its parameters are (see the galaxy
// screen's draft).
import { useMemo } from 'react';
import { isObject, type Defs, type Options } from '@/entities/library/schema';
import { lackingOf, withDefaults } from '@/entities/parameter/params';
import { same, useSaveBlocks } from '@/features/drafts/editing';
import { useEdits } from '@/features/drafts/history';
import {
  useBlockPath,
  useLensDescription,
  useOptionalPiece,
  usePiece,
  useProject,
  useSchema,
} from '@/shared/api/queries';
import { hasError } from '@/shared/lib/problems';
import { useUnsaved } from '@/shared/lib/unsaved';

interface LensState {
  options: Options;
  properties: Options;
}

export function useLensDraft(project: string, name: string) {
  const lensPath = useBlockPath(project, 'lenses', name);
  const paramsPath = useBlockPath(project, 'params', name);
  const lensPiece = usePiece(lensPath);
  // (its params block, if the project has one; made as it is saved)
  const paramsBlocks = useProject(project).data?.pieces.params;
  const paramsPiece = useOptionalPiece(paramsPath, paramsBlocks && paramsBlocks.includes(name));
  const schema = useSchema();
  const paramsBlock = isObject(paramsPiece.data) ? paramsPiece.data : undefined;
  const saved = useMemo<LensState | undefined>(
    () =>
      isObject(lensPiece.data)
        ? {
            options: lensPiece.data,
            properties: isObject(paramsBlock?.properties) ? paramsBlock.properties : {},
          }
        : undefined,
    [lensPiece.data, paramsBlock],
  );
  const edits = useEdits(saved);
  const draft = edits.value;
  const state = draft ?? saved;
  // (a value for each parameter is saved, as its box shows it: a lens
  // whose file lacks some is not as saved, though not edited)
  const description = useLensDescription(project, state?.options);
  const described =
    description.data && !description.isPlaceholderData && !hasError(description.data.problems)
      ? description.data.parameters
      : null;
  const properties = useMemo(
    () => (state && described ? withDefaults(state.properties, described) : state?.properties),
    [state, described],
  );
  const paramsDirty = !same(properties, saved?.properties);
  const dirty =
    state !== undefined &&
    saved !== undefined &&
    (paramsDirty || !same(state.options, saved.options));
  useUnsaved(dirty && draft !== null);
  const saving = useSaveBlocks(
    project,
    [
      { folder: 'lenses', name, saved: saved?.options },
      { folder: 'params', name, saved: paramsBlock },
    ],
    draft !== null,
  );
  const save = async () => {
    if (!dirty) return;
    // (the other options of the params block, e.g. its priors, as they
    // were)
    if (
      await saving.save([state.options, paramsDirty ? { ...paramsBlock, properties } : paramsBlock])
    )
      edits.settle(state);
  };
  return {
    state,
    // (not of a params block that cannot be read: its values are not
    // the defaults)
    loaded: saved !== undefined && !paramsPiece.isPending && !paramsPiece.error,
    error: lensPiece.error ?? paramsPiece.error ?? schema.error,
    defs: schema.data?.$defs as Defs | undefined,
    dirty,
    lacking: draft === null && saved && described ? lackingOf(saved.properties, described) : 0,
    edit: (next: (state: LensState) => LensState) =>
      saved && edits.set((current) => next(current ?? saved)),
    revert: () => edits.set(null),
    undo: edits.undo,
    redo: edits.redo,
    canUndo: edits.canUndo,
    canRedo: edits.canRedo,
    save,
    saving: saving.isPending,
    saveError: saving.error,
  };
}

export type LensDraft = ReturnType<typeof useLensDraft>;
