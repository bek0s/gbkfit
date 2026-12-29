import { usePsfView } from '@/shared/api/queries';
import { pairOf } from './drawnOn';
import { PsfFigure } from './PsfFigure';
import { PsfResolution } from './PsfResolution';
import { ResponseScreen } from './ResponseScreen';
import { useResponse } from './useResponse';

export function PsfScreen({ name }: { name: string }) {
  const response = useResponse('psf', name);
  const { project, drawn, grid, step } = response;
  const psf = usePsfView(project, drawn ?? {}, pairOf(step), drawn !== undefined).data;
  return (
    <ResponseScreen
      response={response}
      used={psf?.step ?? null}
      unit="″"
      figure={(options, scale) => (
        <PsfFigure
          project={project}
          options={options}
          step={step}
          scale={scale}
          problem={grid.problem}
        />
      )}
      resolution={(options) => <PsfResolution project={project} options={options} step={step} />}
    />
  );
}
