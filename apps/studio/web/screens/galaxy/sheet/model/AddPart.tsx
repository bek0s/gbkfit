import { startOfPart, withDirection, type PartInfo } from '@/entities/galaxy/parts';
import { startOf } from '@/entities/library/newItems';
import { optionAbout, typesOf } from '@/entities/library/schema';
import type { Path } from '@/shared/lib/options';
import { Menu } from '@/shared/ui/overlay/Menu';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { useGalaxySheet } from '../context';
import { useShowItem } from './PartItem';
import { wordOf } from './words';

// The button that adds a missing part to a component, e.g. '+ Add selection', and unfolds it. If
// the part can have several types, the button opens a menu of them.
export function AddPart({ part, path }: { part: PartInfo; path: Path }) {
  const { defs, set } = useGalaxySheet();
  const show = useShowItem();
  const title = optionAbout(part, part.option);
  const add = (value: unknown) => {
    set(path, value);
    show(part.option);
  };
  const { family } = part;
  return family === null ? (
    <AddButton what={wordOf(part)} title={title} onClick={() => add(startOfPart(defs, part))} />
  ) : (
    <AddTyped
      part={part}
      title={title}
      onAdd={(type) => add(withDirection(startOf(defs, family, type), part))}
    />
  );
}

// The button that adds an entry to a list, e.g. a trait, with a menu of the types
export function AddTyped({
  part,
  title,
  onAdd,
}: {
  part: PartInfo;
  title?: string;
  onAdd: (type: string) => void;
}) {
  const { defs } = useGalaxySheet();
  const types = typesOf(defs, part.family!, part.types);
  const what = wordOf(part);
  const [only] = types;
  return types.length === 1 ? (
    <AddButton what={what} title={title ?? only.description} onClick={() => onAdd(only.value)} />
  ) : (
    <Menu
      label={`Add ${what}`}
      width={300}
      entries={types.map(({ value, label, description }) => ({
        label,
        description,
        onClick: () => onAdd(value),
      }))}
      target={<AddButton what={what} title={title} />}
    />
  );
}
