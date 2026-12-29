import type { Options } from '@/entities/library/schema';
import { useLsfView } from '@/shared/api/queries';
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
  project,
  name,
  options,
  units,
  isKnown,
}: {
  project: string;
  name: string;
  options: Options;
  units: LsfUnits;
  // Whether the units are of these options: those of the options before stand in
  // while the library describes these
  isKnown: boolean;
}) {
  const isAsGiven = units.own !== null && (!units.areOfChannels || units.own === 'pix');
  const isInVelocity = units.rest !== null || units.areOfChannels;
  const given = useLsfView(
    project,
    options,
    { step: null, rest: null, unit: units.own === 'km/s' ? null : units.own, channel: null },
    isAsGiven && isKnown,
  ).data;
  const hasBoth = isAsGiven && isInVelocity;
  return (
    <Section id="lsf-resolution" title="Resolution">
      {hasBoth && <RowsCaption>As given</RowsCaption>}
      {(isAsGiven || !isInVelocity) && (
        <Widths lsf={isAsGiven ? given : undefined} isVelocity={!isInVelocity} />
      )}
      {hasBoth && <RowsCaption>In velocity</RowsCaption>}
      {isInVelocity && (
        <InVelocity
          project={project}
          name={name}
          options={options}
          units={units}
          isKnown={isKnown}
        />
      )}
    </Section>
  );
}
