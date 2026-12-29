import { usePsfDrawing } from '@/entities/response/queries';
import type { PsfRequest } from '@/shared/api/contract';
import { useLast, useLastError } from '@/shared/lib/useLast';
import { PictureBody } from '@/shared/ui/view/Picture';
import { FigureName, Undrawn } from './FigureName';
import { PsfPlot } from './PsfPlot';
import type { Scale } from './scale';

// A PSF drawn by the server; while it cannot be, the last drawing of it, dimmed
export function PsfFigure({
  asked,
  scale,
  problem,
}: {
  asked: PsfRequest | null;
  scale: Scale;
  // What is wrong with what it is drawn on
  problem: string | null;
}) {
  const view = usePsfDrawing(asked);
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
