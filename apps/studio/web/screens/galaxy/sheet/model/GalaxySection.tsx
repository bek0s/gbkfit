import { optionAbout, propertiesOf, withinBounds, type Schema } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import { lengthText } from '@/shared/lib/sky';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { PlainSection, SectionHead } from '@/shared/ui/sheet/PlainSection';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { TypeRow } from './Member';
import { ParamRows } from './ParamRows';

// The galaxy as a whole: its distance, with the length of an arcsec there in the
// head, and its redshift; and the home of the problems of no other place
export function GalaxySection() {
  const { kpcPerArcsec } = useGalaxySheet();
  return (
    <PlainSection>
      <ProblemField path={[]} label="Galaxy">
        <SectionHead note={kpcPerArcsec !== null && `1″ = ${lengthText(kpcPerArcsec, 3)}`}>
          Galaxy
        </SectionHead>
      </ProblemField>
      <Rows>
        <Distance />
        <Redshift />
      </Rows>
    </PlainSection>
  );
}

function Distance() {
  const { defs, options, params, set } = useGalaxySheet();
  const path = ['distance'];
  return (
    <ProblemField path={path} label="Distance">
      <TypeRow
        family="distance"
        value={options.distance}
        onChange={(next) => set(path, next)}
        title="Distance"
        about={optionAbout(propertiesOf(defs.Galaxy).distance, 'distance')}
        label="The distance of the galaxy"
        none="None"
      />
      <ParamRows params={ownedBy(params, path)} />
    </ProblemField>
  );
}

function Redshift() {
  const { defs, options, set } = useGalaxySheet();
  const path = ['redshift'];
  // Blueshifts too, above -1
  const node = propertiesOf(defs.Galaxy).redshift;
  const numbers = ((node?.anyOf ?? [node]) as Schema[]).filter(({ type }) => type === 'number');
  return (
    <ProblemField path={path} label="Redshift">
      <Row
        label="Redshift"
        about="The redshift of the galaxy: of its lines, and the dimming of its light"
        control={
          <NumberInput
            value={options.redshift}
            label="The redshift of the galaxy"
            placeholder="0"
            valid={(value) => withinBounds(value, numbers)}
            onChange={(value) => set(path, value === 0 ? undefined : value)}
            onClear={() => set(path, undefined)}
          />
        }
      />
    </ProblemField>
  );
}
