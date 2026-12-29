import { retyped, typesOf, type Options, type Path } from '@/entities/library/schema';
import { Select } from '@/shared/ui/field/Select';
import { Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useOptionsScope } from './context';

// The type of a member of a family that has a sheet of its own: another one
// keeps the options that it has too, and starts the others as the library does
export function TypeRow({
  title,
  label,
  family,
  value,
  onChange,
  path,
}: {
  title: string;
  // Of its menu
  label: string;
  family: string;
  value: Options;
  onChange: (value: Options) => void;
  // That of the member
  path: Path;
}) {
  const { defs } = useOptionsScope();
  const types = typesOf(defs, family);
  return (
    <ProblemField path={[...path, 'type']} label={title}>
      <Row
        label={title}
        control={
          <Select
            label={label}
            title={types.find((type) => type.value === value.type)?.description}
            value={typeof value.type === 'string' ? value.type : null}
            options={types}
            onChange={(type) => onChange(retyped(defs, family, value, type))}
          />
        }
      />
    </ProblemField>
  );
}
