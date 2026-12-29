import { optionAbout, propertiesOf, withinBounds, type Schema } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/params';
import { lengthText } from '@/shared/lib/sky';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { SheetBlock, SheetHead } from '@/shared/ui/sheet/SheetBlock';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useGalaxySheet } from '../context';
import { TypeRow } from './Member';
import { ParamRows } from './ParamRows';

// The galaxy as a whole: its distance, with the length of an arcsec there in the
// head, and its redshift; and the home of the problems of no other place
export function GalaxyBlock() {
  const { kpcPerArcsec } = useGalaxySheet();
  return (
    <SheetBlock>
      <ProblemField path={[]} label="Galaxy">
        <SheetHead note={kpcPerArcsec !== null && `1″ = ${lengthText(kpcPerArcsec, 3)}`}>
          Galaxy
        </SheetHead>
      </ProblemField>
      <Rows>
        <Distance />
        <Redshift />
      </Rows>
    </SheetBlock>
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
  const { redshift } = options;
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
            value={typeof redshift === 'number' ? redshift : undefined}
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
