import { useLibrary } from '@/entities/library/queries';
import { startOf } from '@/entities/library/newItems';
import { typesOf } from '@/entities/library/schema';
import { openPiece } from '@/entities/location/pageLocation';
import { Button } from '@/shared/ui/button/Button';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';
import { KeptValue } from './KeptValue';

// The input of an option that names a piece of the project in place of a member of a family, e.g.
// the PSF that correlates a noise. The user can choose another piece, or give the options here
// instead.
export function PieceInput({
  reading: { family },
  value,
  onChange,
}: Omit<InputProps<'piece'>, 'option'>) {
  const { defs, pieces } = useOptionsScope();
  const folders = useLibrary().data?.piece_folders ?? [];
  const folder = folders.find((each) => each.family === family)?.folder;
  if (folder === undefined) return <KeptValue value={value} onChange={onChange} />;
  const name = String(value);
  const names = pieces[folder] ?? [];
  const isMissing = !names.includes(name);
  const [first] = typesOf(defs, family);
  return (
    <>
      <ChoiceBox
        label={`The ${family} of the project`}
        text={isMissing ? `${name} (missing)` : name}
        invalid={isMissing}
        entries={[
          ...names.map((each) => ({
            label: each,
            current: each === name,
            onClick: () => onChange(each),
          })),
          { line: true },
          {
            label: 'Options here instead',
            onClick: () => onChange(startOf(defs, family, first.value)),
          },
        ]}
      />
      {!isMissing && (
        <Button
          kind="small"
          title={`Open the ${family} ${name}`}
          onClick={() => openPiece(folder, name)}
        >
          Open
        </Button>
      )}
    </>
  );
}
