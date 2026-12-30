import { useDebouncedValue } from '@mantine/hooks';
import { useState } from 'react';
import { useProjectPath } from '@/entities/location/pageLocation';
import { useProject } from '@/entities/project/queries';
import { useLsfDrawing } from '@/entities/response/queries';
import type { Draft } from '@/shared/api/contract';
import { KMS, unitText } from '@/shared/lib/units';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { UnitMenu } from '@/shared/ui/field/UnitMenu';
import { splitQuantity, useQuantity } from '@/shared/ui/field/useQuantity';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Row } from '@/shared/ui/sheet/Row';
import { stepWidth, type GridSource } from './drawnOn';
import type { LsfUnits } from './lsfUnits';
import { useGrid } from './useGrid';
import { useObservationsWith } from './useObservationsWith';
import { Widths } from './Widths';

// A calculator for the width of an LSF in km/s. Widths in wavelength or frequency need the rest of
// a line, and widths in pixels need the width of the channels. Both come from a piece of the
// project, or are typed. The calculator changes nothing in the project.
export function InVelocity({
  name,
  lsf,
  units,
}: {
  name: string;
  // See LsfResolution
  lsf: Draft | null;
  units: LsfUnits;
}) {
  const project = useProjectPath();
  const [of, setOf] = useState<GridSource | null>(null);
  const grid = useGrid(project, 'lsf', of);

  const [typedRest, setTypedRest] = useState<string | undefined>(undefined);
  const [typedChannel, setTypedChannel] = useState<number | undefined>(undefined);
  const [settledRest] = useDebouncedValue(typedRest, 120);
  const [settledChannel] = useDebouncedValue(typedChannel, 120);
  const typing = useQuantity(
    typedRest,
    units.rest?.kinds ?? {},
    setTypedRest,
    units.rest ? [units.rest.unit] : [],
  );

  const needsRest = units.rest !== null;
  const needsChannel = units.areOfChannels;
  const rest = needsRest ? (of ? grid.rest : (settledRest ?? null)) : null;
  const channel = needsChannel ? (of ? stepWidth(grid.step) : (settledChannel ?? null)) : null;
  const isReady = (!needsRest || rest !== null) && (!needsChannel || channel !== null);
  const view = useLsfDrawing(
    lsf && isReady ? { ...lsf, rest, unit: KMS, data_channel_width: channel } : null,
  );
  const lacks = [
    ...(needsRest && rest === null ? ['no rest of a line'] : []),
    ...(needsChannel && channel === null ? ['no channels'] : []),
  ];
  const why =
    of && !grid.isPending && lacks.length > 0
      ? `${of.name} gives ${lacks.join(' and ')}`
      : isReady
        ? (view.error?.message ?? null)
        : null;

  const [givenRest, givenUnit] = splitQuantity(of ? (rest ?? '') : '');
  const placeholder = of ? 'none' : 'value';
  return (
    <>
      <Row
        label="At"
        about="What gives what its widths need to be in km/s"
        control={<SourceMenu project={project} name={name} of={of} onChange={setOf} />}
      />
      {units.rest !== null && (
        <Row
          label="Rest"
          about="The rest of a line: its widths of wavelength or frequency span km/s by it"
          unit={
            of ? (
              unitText(givenUnit)
            ) : (
              <UnitMenu
                label="The unit of the rest"
                unit={typing.unit}
                kinds={units.rest.kinds}
                onChange={typing.setUnit}
              />
            )
          }
          control={
            <NumberInput
              value={of ? (givenRest === '' ? undefined : Number(givenRest)) : typing.number}
              label="The rest of a line"
              placeholder={placeholder}
              disabled={of !== null}
              onChange={typing.setNumber}
              onClear={() => typing.setNumber(undefined)}
            />
          }
        />
      )}
      {needsChannel && (
        <Row
          label="Channel width"
          about="The width of the channels of the data: its widths in pixels and its Hanning smoothing are of them"
          unit="km/s"
          control={
            <NumberInput
              value={of ? (channel ?? undefined) : typedChannel}
              label="The width of the channels of the data"
              placeholder={placeholder}
              valid={(width) => width > 0}
              allowed="above 0"
              disabled={of !== null}
              onChange={setTypedChannel}
              onClear={() => setTypedChannel(undefined)}
            />
          }
        />
      )}
      <Widths lsf={isReady && !view.error ? view.data : undefined} isVelocity why={why} />
    </>
  );
}

// The menu that chooses where the rest and the channels come from: a piece of the project, or typed
// values
function SourceMenu({
  project,
  name,
  of,
  onChange,
}: {
  project: string;
  name: string;
  of: GridSource | null;
  onChange: (of: GridSource | null) => void;
}) {
  const datasets = useProject(project).data?.names.datasets ?? [];
  const { users, others } = useObservationsWith(project, 'lsfs', name);
  const entriesOf = (
    section: string,
    source: GridSource['source'],
    names: string[],
  ): MenuEntry[] =>
    names.length === 0
      ? []
      : [
          { section },
          ...names.map((each) => ({
            label: each,
            current: of?.source === source && of.name === each,
            onClick: () => onChange({ source, name: each }),
          })),
        ];
  return (
    <ChoiceBox
      label="What gives what its widths need to be in km/s"
      text={of?.name ?? 'Custom'}
      entries={[
        { label: 'Custom', current: of === null, onClick: () => onChange(null) },
        ...entriesOf('Observations that use it', 'observation', users),
        ...entriesOf(
          users.length > 0 ? 'Other observations' : 'Observations',
          'observation',
          others,
        ),
        ...entriesOf('Datasets', 'dataset', datasets),
      ]}
    />
  );
}
