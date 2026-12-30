import { useState } from 'react';
import { useProjectPath } from '@/entities/location/pageLocation';
import { useLsfDescription, usePsfDescription } from '@/entities/response/queries';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { typedStep, type DrawnOn, type Family } from './drawnOn';
import { useGrid } from './useGrid';

export type EditedResponse = ReturnType<typeof useResponse>;

// The state of the screen of a response: its options, the description by the library, and the
// pixels or channels that it is drawn on.
export function useResponse(family: Family, name: string) {
  const project = useProjectPath();
  const folder = `${family}s` as const;
  const edited = useEditedPiece(project, folder, name);
  // While the options change quickly, only the settled options are drawn
  const drawn = useSettled(edited.options, 120);

  const [on, setOn] = useState<DrawnOn>({ source: 'own' });
  // The piece whose pixels or channels are used; null if no piece is chosen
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
    // The units of the widths of an LSF; null if it has an error. While new options are described,
    // the units are still those of the options before.
    units: ofLsf.data?.units ?? null,
    isDescribed: described.data !== undefined && described.isCurrent,
  };
}
