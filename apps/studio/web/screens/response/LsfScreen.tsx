import { useMemo } from 'react';
import { unitKinds } from '@/entities/library/schema';
import { useLsfDrawing } from '@/entities/response/queries';
import type { LsfRequest } from '@/shared/api/contract';
import { KMS, unitText } from '@/shared/lib/units';
import { stepWidth } from './drawnOn';
import { LsfFigure, type LsfDrawing } from './LsfFigure';
import { LsfResolution } from './LsfResolution';
import { NOT_KNOWN, unitsOf, type LsfUnits } from './lsfUnits';
import { ResponseScreen } from './ResponseScreen';
import { useResponse, type EditedResponse } from './useResponse';

export function LsfScreen({ name }: { name: string }) {
  const response = useResponse('lsf', name);
  const { project, edited, step, grid } = response;
  const unitsByKind = useMemo(() => unitKinds(edited.defs ?? {}), [edited.defs]);
  const units = response.units === null ? NOT_KNOWN : unitsOf(response.units, unitsByKind);
  const isKnown = response.units !== null && response.isDescribed;
  const drawing = drawingOf(response, units, isKnown);
  const lsf = useLsfDrawing(drawing.asked).data;
  return (
    <ResponseScreen
      response={response}
      // Of one that is not drawn, that of what it is drawn on, not of the last
      // drawing
      used={drawing.asked && lsf ? [lsf.channel_width] : step}
      unit={unitText(drawing.unit)}
      figure={(_, scale) => <LsfFigure drawing={drawing} scale={scale} problem={grid.problem} />}
      resolution={(options) => (
        <LsfResolution
          name={name}
          // Those of the options before stand in while the library describes these
          lsf={isKnown ? { project, content: options } : null}
          units={units}
        />
      )}
    />
  );
}

// An LSF is drawn on the data of a piece as the model draws it there, in km/s of
// the channels of the data at their rest, which its widths may need; or else by
// itself, in the unit of its widths, which needs no rest.
function drawingOf(
  { draft, units: described, problems, of, grid, step }: EditedResponse,
  units: LsfUnits,
  isKnown: boolean,
): LsfDrawing {
  const lacksRest = of !== null && units.rest !== null && grid.rest === null;
  const hasAxis = of !== null || units.own !== null;
  const unit = (of === null ? units.own : null) ?? KMS;
  const asked = (): LsfRequest | null =>
    draft && isKnown && hasAxis && !lacksRest
      ? {
          ...draft,
          channel_width: stepWidth(step),
          rest: of !== null && units.rest !== null ? grid.rest : null,
          unit,
          data_channel_width: null,
        }
      : null;
  const wanting = () => {
    if (described === null) return null;
    if (!hasAxis)
      return `Widths in ${units.given.map((unit) => unitText(unit)).join(' and ')} share no axis: choose an observation or a dataset`;
    if (lacksRest && !grid.isPending)
      return `${of.name} gives no rest of a line, which widths in ${unitText(units.rest?.unit)} need`;
    return null;
  };
  return {
    asked: asked(),
    unit,
    error: problems.find(({ severity }) => severity === 'error')?.message ?? null,
    wanting: wanting(),
  };
}
