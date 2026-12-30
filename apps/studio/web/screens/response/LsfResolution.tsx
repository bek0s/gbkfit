import { useLsfDrawing } from '@/entities/response/queries';
import type { Draft } from '@/shared/api/contract';
import { RowsCaption } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { InVelocity } from './InVelocity';
import type { LsfUnits } from './lsfUnits';
import { Widths } from './Widths';

// The resolution of an LSF. It does not depend on the channels that the LSF is drawn on. The widths
// are shown in their own unit, and also in velocity if they have another unit. If only some widths
// depend on the channels of the data, the resolution is only in velocity.
export function LsfResolution({
  name,
  lsf,
  units,
}: {
  name: string;
  // null while the units are not known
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
