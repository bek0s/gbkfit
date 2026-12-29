import { useDebouncedValue } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import { useProjectPath } from '@/entities/project/place';
import { useLsfDescription, usePsfDescription } from '@/entities/response/queries';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import type { Problem } from '@/shared/lib/problems';
import { typedStep, type DrawnOn, type Family } from './drawnOn';
import { useGrid } from './useGrid';

export type EditedResponse = ReturnType<typeof useResponse>;

// A response that is edited, the library's description of it, and what it is
// drawn on.
export function useResponse(family: Family, name: string) {
  const project = useProjectPath();
  const folder = `${family}s` as const;
  const edited = useEditedBlock(project, folder, name);
  // Drawn as its options settle while they change
  const [settled] = useDebouncedValue(edited.options, 120);
  const drawn = settled ?? edited.options;

  const [on, setOn] = useState<DrawnOn>({ source: 'own' });
  // The block it is drawn on the data of
  const of = on.source === 'dataset' || on.source === 'observation' ? on : null;
  const grid = useGrid(project, family, of);
  const step = on.source === 'typed' ? typedStep(on.x, on.y, family) : grid.step;

  const draft = drawn ? { project, content: drawn } : null;
  const ofPsf = usePsfDescription(family === 'psf' ? draft : null);
  const ofLsf = useLsfDescription(family === 'lsf' ? draft : null);
  const { data, error, isPlaceholderData } = family === 'psf' ? ofPsf : ofLsf;
  const problems = useMemo<Problem[]>(
    () => [
      ...(data?.problems ?? []),
      ...(error ? [{ severity: 'error' as const, path: [], message: error.message }] : []),
    ],
    [data, error],
  );
  return {
    family,
    project,
    folder,
    name,
    edited,
    drawn,
    on,
    setOn,
    of,
    grid,
    step,
    problems,
    draft,
    // The units of the widths of an LSF without an error; those of the options
    // before stand in while these are described
    units: ofLsf.data?.units ?? null,
    isDescribed: data !== undefined && !isPlaceholderData,
  };
}
