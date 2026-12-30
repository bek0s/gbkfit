import { usePsfDrawing } from '@/entities/response/queries';
import { stepPair } from './drawnOn';
import { PsfFigure } from './PsfFigure';
import { PsfResolution } from './PsfResolution';
import { ResponseScreen } from './ResponseScreen';
import { useResponse } from './useResponse';

export function PsfScreen({ name }: { name: string }) {
  const response = useResponse('psf', name);
  const { draft, grid, step } = response;
  const asked = draft && { ...draft, pixel_scale: stepPair(step) };
  const psf = usePsfDrawing(asked).data;
  return (
    <ResponseScreen
      response={response}
      used={psf?.pixel_scale ?? null}
      unit="″"
      figure={(_, scale) => <PsfFigure asked={asked} scale={scale} problem={grid.problem} />}
      resolution={() => <PsfResolution psf={psf} />}
    />
  );
}
