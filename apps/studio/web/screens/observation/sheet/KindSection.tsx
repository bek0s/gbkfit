import { memberOf, type Schema } from '@/entities/library/schema';
import { kindsOf } from '@/entities/observation/kinds';
import { retypedObservation } from '@/entities/observation/otherKind';
import { useOptionsScope } from '@/features/options/context';
import type { Options } from '@/shared/lib/options';
import { Select } from '@/shared/ui/field/Select';
import { PlainSection } from '@/shared/ui/sheet/PlainSection';
import { Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';

// The section with the kind of the observation, which decides the options that the observation has.
// The menu has a line of text about each kind.
export function KindSection({
  options,
  member,
  onChange,
}: {
  options: Options;
  member: Schema | undefined;
  onChange: (options: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const kinds = kindsOf(defs);
  const current = kinds.find((k) => k.type === options.type);
  return (
    <PlainSection id="ob-kind">
      <ProblemField path={[]} label="The observation">
        <Row
          heading
          label="Kind"
          note={current?.line ?? ' '}
          control={
            <Select
              label="Its kind"
              title={typeof member?.description === 'string' ? member.description : undefined}
              width={320}
              value={typeof options.type === 'string' ? options.type : null}
              options={kinds.map((k) => ({ value: k.type, label: k.title, description: k.line }))}
              onChange={(type) =>
                onChange(
                  retypedObservation(
                    options,
                    member,
                    memberOf(defs, 'observation', type),
                    type,
                    defs,
                  ),
                )
              }
            />
          }
        />
      </ProblemField>
    </PlainSection>
  );
}
