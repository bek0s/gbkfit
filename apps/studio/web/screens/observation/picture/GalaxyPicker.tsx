import { knobSpans, type TestKnobs } from '@/entities/observation/testGalaxy';
import { useProject } from '@/entities/project/queries';
import { SpanSlider } from '@/features/parameters/SpanSlider';
import type { Placement } from '@/shared/api/contract';
import { readable } from '@/shared/lib/format';
import { offsetText } from '@/shared/lib/sky';
import { Button } from '@/shared/ui/button/Button';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Fact, Row, RowActions } from '@/shared/ui/sheet/Row';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { ToolMenu } from '@/shared/ui/view/ToolBar';
import styles from './ObservationPicture.module.css';
import type { GalaxyShown } from './useGalaxyShown';

interface Knob {
  key: keyof TestKnobs;
  title: string;
  unit: string;
  valid: (value: number) => boolean;
  allowed: string;
}

const KNOBS: Knob[] = [
  {
    key: 'inclination',
    title: 'Inclination',
    unit: '°',
    valid: (v) => v >= 0 && v <= 90,
    allowed: '0 to 90',
  },
  { key: 'angle', title: 'Position angle', unit: '°', valid: Number.isFinite, allowed: 'a number' },
  {
    key: 'size',
    title: 'Size',
    unit: '″',
    valid: (v) => Number.isFinite(v) && v > 0,
    allowed: 'above 0',
  },
  {
    key: 'rotation',
    title: 'Rotation',
    unit: 'km/s',
    valid: (v) => Number.isFinite(v) && v >= 0,
    allowed: '0 or more',
  },
];

// The section that chooses the galaxy of the picture. The test galaxy has a row for each knob. A
// galaxy of the project has rows for its position and its velocity, which cannot be changed here.
export function GalaxyPicker({
  project,
  shown,
  galaxies,
  fieldWidth,
  hasVelocities,
  placement,
  onOpen,
}: {
  project: string;
  shown: GalaxyShown;
  // The galaxies of the project
  galaxies: string[];
  fieldWidth: number | null;
  // Whether the observation sees velocities. An image does not.
  hasVelocities: boolean;
  // The placement of the galaxy in the present picture
  placement: Placement | null | undefined;
  onOpen: (name: string) => void;
}) {
  const { picked, pick, knobs, setKnob, shift } = shown;
  const withValues = useProject(project).data?.names.params ?? [];
  const spans = knobSpans(fieldWidth);
  return (
    <section className={styles.shown}>
      <FigureTitle
        title="Galaxy shown"
        end={
          <ToolMenu
            side="end"
            label="The galaxy of the picture"
            text={picked ?? 'Test galaxy'}
            width={280}
            entries={[
              { label: 'Test galaxy', current: picked === null, onClick: () => pick(null) },
              ...(galaxies.length > 0 ? [{ section: 'Of the project' }] : []),
              ...galaxies.map((name) => ({
                label: name,
                current: picked === name,
                onClick: () => pick(name),
              })),
            ]}
          />
        }
      />
      {picked === null ? (
        knobs &&
        KNOBS.filter(({ key }) => key !== 'rotation' || hasVelocities).map(({ key, ...knob }) => (
          <KnobRow
            key={key}
            {...knob}
            value={knobs[key]}
            span={spans[key]}
            onChange={(value) => setKnob(key, value)}
          />
        ))
      ) : (
        <>
          <GalaxyFacts
            params={withValues.includes(picked) ? `params/${picked}` : null}
            placement={placement}
            isMoved={shift !== null}
          />
          <RowActions>
            <Button kind="small" onClick={() => onOpen(picked)}>
              Open {picked}
            </Button>
          </RowActions>
        </>
      )}
    </section>
  );
}

const KnobRow = ({
  title,
  unit,
  valid,
  allowed,
  value,
  span,
  onChange,
}: Omit<Knob, 'key'> & {
  value: number;
  span: [number, number];
  onChange: (value: number) => void;
}) => (
  <Row
    label={title}
    unit={unit}
    control={
      <>
        <NumberInput
          value={value}
          label={title}
          valid={valid}
          allowed={allowed}
          onChange={onChange}
        />
        <SpanSlider span={span} value={value} label={title} isTabStop onChange={onChange} />
      </>
    }
  />
);

// The rows of a galaxy of the project: the file that has the values of its parameters, its centre
// and its velocity. `params` is null if the parameters have their defaults.
function GalaxyFacts({
  params,
  placement,
  isMoved,
}: {
  params: string | null;
  placement: Placement | null | undefined;
  isMoved: boolean;
}) {
  const { centre = null, systemic_velocity: velocity = null } = placement ?? {};
  return (
    <>
      <Fact label="Parameters">{params ?? 'by default'}</Fact>
      <Fact
        label="Centre"
        about="From the reference position of the observation; +x to the west, +y to the north"
      >
        {centre ? `${offsetText([centre[0], centre[1]], 4)}${isMoved ? ', moved' : ''}` : '—'}
      </Fact>
      <Fact label="Systemic velocity">
        {velocity === null ? '—' : `${readable(velocity, 4)} km/s`}
      </Fact>
    </>
  );
}
