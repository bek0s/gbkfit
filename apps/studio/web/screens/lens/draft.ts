// The draft of a lens of the project: its options (the piece of the lens)
// and the properties of its parameters (the params block of the same name,
// params/<name>, by the names of the lens: e.g. sie_theta_e), edited as one
// and saved together, as a galaxy and its parameters are (see the galaxy
// screen's draft).
import { useMemo } from 'react';
import { useBlockPath, useOptionalPiece, usePiece, useProject, useSchema } from '../../api/queries';
import { useEdits } from '../../components/history';
import { isObject, type Defs, type Options } from '../../components/schema';
import { useSaveBlocks, useUnsaved } from '../editing';

export interface LensState {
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
    () => (isObject(lensPiece.data) ? { options: lensPiece.data, properties: isObject(paramsBlock?.properties) ? paramsBlock.properties : {} } : undefined),
    [lensPiece.data, paramsBlock],
  );
  const edits = useEdits(saved);
  const draft = edits.value;
  const state = draft ?? saved;
  const dirty = draft !== null && JSON.stringify(draft) !== JSON.stringify(saved);
  useUnsaved(dirty);
  const paramsDirty = draft !== null && JSON.stringify(draft.properties) !== JSON.stringify(saved?.properties);
  const saving = useSaveBlocks(
    project,
    [
      { folder: 'lenses', name, saved: saved?.options },
      { folder: 'params', name, saved: paramsBlock },
    ],
    draft !== null,
  );
  const save = async () => {
    if (!dirty || draft === null) return;
    // (the other options of the params block, e.g. its priors, as they
    // were)
    await saving.mutateAsync([draft.options, paramsDirty ? { ...paramsBlock, properties: draft.properties } : paramsBlock]);
    edits.settle(draft);
  };
  return {
    state,
    // (not of a params block that cannot be read: its values are not
    // the defaults)
    loaded: saved !== undefined && !paramsPiece.isPending && !paramsPiece.error,
    error: lensPiece.error ?? paramsPiece.error ?? schema.error,
    defs: schema.data?.$defs as Defs | undefined,
    dirty,
    edit: (next: (state: LensState) => LensState) => saved && edits.set((current) => next(current ?? saved)),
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

