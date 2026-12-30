import { usePsfDrawing } from '@/entities/response/queries';
import type { PsfRequest } from '@/shared/api/contract';
import { useLastAnswer } from '@/shared/lib/useLast';
import { PictureBody } from '@/shared/ui/view/Picture';
import { FigureName, Undrawn } from './FigureName';
import { PsfPlot } from './PsfPlot';
import type { ResponseScale } from './scale';

// A PSF drawn by the server; while it cannot be, the last drawing of it, dimmed
export function PsfFigure({
  asked,
  scale,
  problem,
}: {
  asked: PsfRequest | null;
  scale: ResponseScale;
  // What is wrong with what it is drawn on
  problem: string | null;
}) {
  const { data: psf, error: failure } = useLastAnswer(usePsfDrawing(asked));
  const error = failure?.message ?? null;
  const why = psf ? error : null;
  return (
    <PictureBody stale={why !== null}>
      <FigureName title="On the sky" scale={scale} problem={problem} error={why} />
      {psf ? <PsfPlot psf={psf} scale={scale} /> : <Undrawn error={error} />}
    </PictureBody>
  );
}
