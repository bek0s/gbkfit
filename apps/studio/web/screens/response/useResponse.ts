import { useState } from 'react';
import { useProjectPath } from '@/entities/location/pageLocation';
import { useLsfDescription, usePsfDescription } from '@/entities/response/queries';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { typedStep, type DrawnOn, type Family } from './drawnOn';
import { useGrid } from './useGrid';

export type EditedResponse = ReturnType<typeof useResponse>;

// A response that is edited, the library's description of it, and what it is
// drawn on.
export function useResponse(family: Family, name: string) {
  const project = useProjectPath();
  const folder = `${family}s` as const;
  const edited = useEditedPiece(project, folder, name);
  // Drawn as its options settle while they change
  const drawn = useSettled(edited.options, 120);

  const [on, setOn] = useState<DrawnOn>({ source: 'own' });
  // The piece it is drawn on the data of
  const of = on.source === 'dataset' || on.source === 'observation' ? on : null;
  const grid = useGrid(project, family, of);
  const step = on.source === 'typed' ? typedStep(on.x, on.y, family) : grid.step;

  const draft = drawn ? { project, content: drawn } : null;
  const ofPsf = usePsfDescription(family === 'psf' ? draft : null);
  const ofLsf = useLsfDescription(family === 'lsf' ? draft : null);
  const described = family === 'psf' ? ofPsf : ofLsf;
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
    problems: described.problems,
    draft,
    // The units of the widths of an LSF without an error; those of the options
    // before stand in while these are described
    units: ofLsf.data?.units ?? null,
    isDescribed: described.data !== undefined && described.isCurrent,
  };
}
