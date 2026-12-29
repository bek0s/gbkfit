import { useMemo } from 'react';
import { unitKinds } from '@/entities/library/schema';
import { useLsfView, type LsfAt } from '@/shared/api/queries';
import { unitText } from '@/shared/lib/units';
import { widthOf } from './drawnOn';
import { LsfFigure, type LsfDrawing } from './LsfFigure';
import { LsfResolution } from './LsfResolution';
import { NOT_KNOWN, unitsOf, type LsfUnits } from './lsfUnits';
import { ResponseScreen } from './ResponseScreen';
import { useResponse, type EditedResponse } from './useResponse';

export function LsfScreen({ name }: { name: string }) {
  const response = useResponse('lsf', name);
  const { project, edited, drawn, widths, step, grid } = response;
  const unitsByKind = useMemo(() => unitKinds(edited.defs ?? {}), [edited.defs]);
  const units = widths === null ? NOT_KNOWN : unitsOf(widths, unitsByKind);
  const isKnown = widths !== null && response.isDescribed;
  const drawing = drawingOf(response, units, isKnown);
  const lsf = useLsfView(
    project,
    drawn ?? {},
    drawing.at,
    drawn !== undefined && drawing.isReady,
  ).data;
  return (
    <ResponseScreen
      response={response}
      // Of one that is not drawn, that of what it is drawn on, not of the last
      // drawing
      used={drawing.isReady && lsf ? [lsf.step] : step}
      unit={unitText(drawing.at.unit ?? 'km/s')}
      figure={(options, scale) => (
        <LsfFigure
          project={project}
          options={options}
          drawing={drawing}
          scale={scale}
          problem={grid.problem}
        />
      )}
      resolution={(options) => (
        <LsfResolution
          project={project}
          name={name}
          options={options}
          units={units}
          isKnown={isKnown}
        />
      )}
    />
  );
}

// An LSF is drawn on the data of a block as the model draws it there, in km/s of
// the channels of the data at their rest, which its widths may need; or else by
// itself, in the unit of its widths, which needs no rest.
function drawingOf(
  { widths, problems, of, grid, step }: EditedResponse,
  units: LsfUnits,
  isKnown: boolean,
): LsfDrawing {
  const lacksRest = of !== null && units.rest !== null && grid.rest === null;
  const hasAxis = of !== null || units.own !== null;
  const at: LsfAt = {
    step: widthOf(step),
    rest: of !== null && units.rest !== null ? grid.rest : null,
    unit: of === null && units.own !== 'km/s' ? units.own : null,
    channel: null,
  };
  const wanting = () => {
    if (widths === null) return null;
    if (!hasAxis)
      return `Widths in ${units.given.map((unit) => unitText(unit)).join(' and ')} share no axis: choose an observation or a dataset`;
    if (lacksRest && !grid.isPending)
      return `${of.name} gives no rest of a line, which widths in ${unitText(units.rest?.unit)} need`;
    return null;
  };
  return {
    at,
    isReady: isKnown && hasAxis && !lacksRest,
    error: problems.find(({ severity }) => severity === 'error')?.message ?? null,
    wanting: wanting(),
  };
}
