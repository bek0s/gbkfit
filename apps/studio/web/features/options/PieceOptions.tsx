import { retyped } from '@/entities/library/newItems';
import { typesOf } from '@/entities/library/schema';
import type { Options } from '@/shared/lib/options';
import { Select } from '@/shared/ui/field/Select';
import { Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useOptionsScope } from './context';
import { MemberOptions } from './OptionRow';

// The options of a piece that is a member of a family, e.g. a PSF, in its sheet:
// its type, and what that takes. Another type keeps the options that it has too,
// and starts the others as the library does.
export function PieceOptions({
  family,
  typeTitle,
  value,
  onChange,
}: {
  family: string;
  // Of its type, e.g. the shape of a PSF
  typeTitle: string;
  value: Options;
  onChange: (value: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const types = typesOf(defs, family);
  return (
    <ProblemField path={[]} label="Options">
      <ProblemField path={['type']} label={typeTitle}>
        <Row
          label={typeTitle}
          control={
            <Select
              label={typeTitle}
              title={types.find((type) => type.value === value.type)?.description}
              value={typeof value.type === 'string' ? value.type : null}
              options={types}
              onChange={(type) => onChange(retyped(defs, family, value, type))}
            />
          }
        />
      </ProblemField>
      <MemberOptions family={family} value={value} onChange={onChange} path={[]} />
    </ProblemField>
  );
}
