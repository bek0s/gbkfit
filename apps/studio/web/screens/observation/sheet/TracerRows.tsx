import { useLines } from '@/entities/library/queries';
import { retyped } from '@/entities/library/newItems';
import {
  formsOf,
  optionAbout,
  propertiesOf,
  typesOf,
  type Schema,
} from '@/entities/library/schema';
import { familyTypesOf } from '@/entities/observation/kinds';
import { BandRows } from '@/features/options/Bands';
import { useOptionsScope } from '@/features/options/context';
import { OptionRow } from '@/features/options/OptionRow';
import { isObject, withKey, type Options } from '@/shared/lib/options';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Row, RowGroup } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';

// The rows of the tracer, which says what light the data trace, e.g. lines, a continuum in a band,
// or the velocities of stars. The default is the first tracer that the kind of the observation
// takes. If this tracer has a band, the band can be set although the tracer is not given.
export function TracerRows({
  options,
  member,
  onChange,
}: {
  options: Options;
  // The schema of the kind of the observation
  member: Schema;
  onChange: (options: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const catalogue = useLines().data ?? [];
  const { tracer } = options;
  const own = isObject(tracer) ? tracer : null;
  const set = (next: unknown) => onChange(withKey(options, 'tracer', next));
  const taken = familyTypesOf(member, 'tracer', defs);
  const types = typesOf(defs, 'tracer', taken);
  const used: Options = own ?? { type: taken?.[0] };
  const properties = propertiesOf(formsOf(defs, 'tracer', used).form);
  const keys = own ? Object.keys(properties).filter((key) => key !== 'type' && key !== 'band') : [];
  return (
    <ProblemField path={['tracer']} label="Tracer">
      <Row
        label="Tracer"
        about={optionAbout(propertiesOf(member).tracer, 'tracer')}
        control={
          <ChoiceBox
            label="What its data trace of the light"
            text={
              own ? (
                (types.find((type) => type.value === own.type)?.label ?? String(own.type))
              ) : (
                <span data-default>By default</span>
              )
            }
            entries={[
              { label: 'By default', current: tracer == null, onClick: () => set(undefined) },
              ...types.map((type) => ({
                label: type.label,
                description: type.description,
                current: own?.type === type.value,
                onClick: () => set(retyped(defs, 'tracer', own ?? {}, type.value)),
              })),
            ]}
          />
        }
      />
      {(properties.band !== undefined || keys.length > 0) && (
        <RowGroup>
          {properties.band && (
            <BandRows
              node={properties.band}
              value={used.band}
              path={['tracer', 'band']}
              onChange={(next) => set(withKey(used, 'band', next))}
            />
          )}
          {keys.map((key) => (
            <OptionRow
              key={key}
              name={key}
              node={properties[key]}
              value={own?.[key]}
              path={['tracer', key]}
              names={
                key === 'lines'
                  ? { none: 'all', known: catalogue.map((line) => line.name) }
                  : { none: 'none' }
              }
              onChange={(next) => set(withKey(own ?? {}, key, next))}
            />
          ))}
        </RowGroup>
      )}
    </ProblemField>
  );
}
