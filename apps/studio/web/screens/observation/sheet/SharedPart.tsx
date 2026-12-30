// A part of an observation that can be shared, i.e. a part of its instrument or its noise. The part
// can be absent. It can have options of its own, with a row for each option. It can also be the
// name of a piece of the project. The options of the piece are then shown and cannot be changed
// here. The user can open the piece, or copy its options into the observation.
import { retyped } from '@/entities/library/newItems';
import { formsOf, optionTitle, propertiesOf, typesOf } from '@/entities/library/schema';
import { openPiece } from '@/entities/location/pageLocation';
import { useOptionsScope } from '@/features/options/context';
import { MemberOptions } from '@/features/options/OptionRow';
import { axesText, readable } from '@/shared/lib/format';
import { isObject, type Options } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { Button } from '@/shared/ui/button/Button';
import { ChoiceButton, ReadBox } from '@/shared/ui/field/Box';
import { Caret } from '@/shared/ui/icons/signs';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Menu } from '@/shared/ui/overlay/Menu';
import { Row, RowActions } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';

export interface PartKind {
  // The name of its option, which is also the name of the family in the library's schema
  key: string;
  title: string;
  // The name of the part in a sentence
  what: string;
  // The folder of the pieces; null if the part cannot be shared
  folder: string | null;
  // The description of an observation without the part
  none: string;
  // Whether the absence of the part must be given as null
  isNeeded?: boolean;
}

// The menu that chooses a part: none, a type with options of its own, a shared piece, or, for a
// PSF, the beam of a dataset
export function PartPick({
  part,
  value,
  beams = [],
  onChange,
}: {
  part: PartKind;
  value: unknown;
  beams?: MenuEntry[];
  onChange: (value: unknown) => void;
}) {
  const { defs, pieces } = useOptionsScope();
  const shared = typeof value === 'string' ? value : null;
  const own = isObject(value) ? value : null;
  const types = typesOf(defs, part.key);
  const names = part.folder ? (pieces[part.folder] ?? []) : [];
  const isUnsaid = value === undefined && part.isNeeded === true;
  const text = shared
    ? `${shared} · shared`
    : own
      ? (types.find((type) => type.value === own.type)?.label ?? String(own.type))
      : isUnsaid
        ? 'Not given'
        : 'None';
  return (
    <Menu
      label={`The ${part.what}`}
      width={300}
      search="by-section"
      entries={[
        {
          label: 'None',
          description: part.none,
          current: value == null && !isUnsaid,
          onClick: () => onChange(part.isNeeded ? null : undefined),
        },
        { section: 'Of its own' },
        ...types.map((type) => ({
          label: type.label,
          description: type.description,
          current: own?.type === type.value,
          onClick: () => onChange(retyped(defs, part.key, own ?? {}, type.value)),
        })),
        ...(names.length > 0 ? [{ section: 'Shared' }] : []),
        ...names.map((name) => ({
          label: name,
          current: name === shared,
          onClick: () => onChange(name),
        })),
        ...(beams.length > 0 ? [{ section: 'Beam of a dataset' }, ...beams] : []),
      ]}
      target={
        <ChoiceButton title={text} faint={value == null} end={<Caret />}>
          {text}
        </ChoiceButton>
      }
    />
  );
}

// The rows with the options of a part. A shared part also has a button that opens the piece, and a
// button that copies its options into the observation.
export function PartRows({
  part,
  path,
  value,
  shared,
  onChange,
}: {
  part: PartKind;
  path: (string | number)[];
  value: unknown;
  // The options of the shared piece; undefined while they are read, null if they cannot be read
  shared: Options | null | undefined;
  onChange: (value: unknown) => void;
}) {
  const { pieces } = useOptionsScope();
  if (isObject(value))
    return <MemberOptions family={part.key} path={path} value={value} onChange={onChange} />;
  if (typeof value !== 'string') return null;
  const { folder } = part;
  const canOpen = folder !== null && (pieces[folder] ?? []).includes(value);
  return (
    <>
      <SharedRows family={part.key} name={value} options={shared} />
      <RowActions>
        {canOpen && (
          <Button kind="small" onClick={() => openPiece(folder, value)}>
            Open {value}
          </Button>
        )}
        {shared && (
          <Button kind="small" onClick={() => onChange({ ...shared })}>
            Make it its own
          </Button>
        )}
      </RowActions>
    </>
  );
}

// The options of a shared piece, which cannot be changed here. If they cannot be read, the reason
// is a problem of the part, and nothing is shown here.
function SharedRows({
  family,
  name,
  options,
}: {
  family: string;
  name: string;
  options: Options | null | undefined;
}) {
  const { defs } = useOptionsScope();
  if (options === undefined) return <Note small>Reading {name}…</Note>;
  if (options === null) return null;
  const properties = propertiesOf(formsOf(defs, family, options).form);
  return Object.entries(options)
    .filter(([key]) => key !== 'type')
    .map(([key, value]) => {
      const unit = properties[key]?.unit;
      return (
        <Row
          key={key}
          label={optionTitle(properties[key], key)}
          about={`Set in ${name}`}
          unit={typeof unit === 'string' ? unitText(unit) : ''}
          control={
            <ReadBox kind={typeof value === 'number' ? 'number' : 'text'}>
              {valueText(value)}
            </ReadBox>
          }
        />
      );
    });
}

function valueText(value: unknown): string {
  if (typeof value === 'number') return readable(value, 4);
  if (typeof value === 'string') return value;
  if (Array.isArray(value) && value.every((v) => typeof v === 'number')) return axesText(value);
  return '…';
}
