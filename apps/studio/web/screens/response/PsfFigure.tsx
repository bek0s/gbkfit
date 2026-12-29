import type { Options } from '@/entities/library/schema';
import { usePsfView } from '@/shared/api/queries';
import { useLast, useLastError } from '@/shared/lib/useLast';
import { PictureBody } from '@/shared/ui/view/Picture';
import { pairOf, type Step } from './drawnOn';
import { FigureName, Undrawn } from './FigureName';
import { PsfPlot } from './PsfPlot';
import type { Scale } from './scale';

// A PSF drawn by the server; while it cannot be, the last drawing of it, dimmed
export function PsfFigure({
  project,
  options,
  step,
  scale,
  problem,
}: {
  project: string;
  options: Options;
  step: Step;
  scale: Scale;
  // What is wrong with what it is drawn on
  problem: string | null;
}) {
  const view = usePsfView(project, options, pairOf(step));
  const psf = useLast(view.data);
  const error = useLastError(view)?.message ?? null;
  const why = psf ? error : null;
  return (
    <PictureBody stale={why !== null}>
      <FigureName title="On the sky" scale={scale} problem={problem} error={why} />
      {psf ? <PsfPlot psf={psf} scale={scale} /> : <Undrawn error={error} />}
    </PictureBody>
  );
}
