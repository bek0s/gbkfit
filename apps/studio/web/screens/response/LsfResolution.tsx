import { useLsfDrawing } from '@/entities/response/queries';
import type { Draft } from '@/shared/api/contract';
import { RowsCaption } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { InVelocity } from './InVelocity';
import type { LsfUnits } from './lsfUnits';
import { Widths } from './Widths';

// The resolution of an LSF by itself, not as it is drawn: its widths as they are
// given, in their unit, and in velocity where that is not theirs. Those of an LSF
// that needs the channels of the data are only in velocity, unless they are all in
// channels.
export function LsfResolution({
  name,
  lsf,
  units,
}: {
  name: string;
  // null: its units are not known yet
  lsf: Draft | null;
  units: LsfUnits;
}) {
  const isAsGiven = units.own !== null && (!units.areOfChannels || units.own === 'pix');
  const isInVelocity = units.rest !== null || units.areOfChannels;
  const given = useLsfDrawing(
    lsf && isAsGiven && units.own !== null ? { ...lsf, unit: units.own } : null,
  ).data;
  const hasBoth = isAsGiven && isInVelocity;
  return (
    <Section id="lsf-resolution" title="Resolution">
      {hasBoth && <RowsCaption>As given</RowsCaption>}
      {(isAsGiven || !isInVelocity) && (
        <Widths lsf={isAsGiven ? given : undefined} isVelocity={!isInVelocity} />
      )}
      {hasBoth && <RowsCaption>In velocity</RowsCaption>}
      {isInVelocity && <InVelocity name={name} lsf={lsf} units={units} />}
    </Section>
  );
}
