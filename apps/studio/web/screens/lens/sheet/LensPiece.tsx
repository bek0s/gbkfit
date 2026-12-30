import { useContext } from 'react';
import { pieceName } from '@/entities/lens/pieces';
import {
  formsOf,
  membersOf,
  propertiesOf,
  requiredOf,
  titleOf,
  typeOf,
  type Defs,
} from '@/entities/library/schema';
import { propertyText } from '@/entities/parameter/text';
import { OptionsContext, useOptionsScope } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRow';
import { SettingRow } from '@/features/parameters/SettingRow';
import type { LensParameter } from '@/shared/api/contract';
import { inSentence, significant } from '@/shared/lib/format';
import { withKey, type Options } from '@/shared/lib/options';
import { EyeButton } from '@/shared/ui/button/EyeButton';
import { IconButton } from '@/shared/ui/button/IconButton';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Piece, PieceBody, PieceHead } from '@/shared/ui/sheet/Piece';
import { Row } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import type { PiecesView } from '../usePiecesView';

// A piece of a lens: a line, which a click selects, for its handles in the picture, and
// unfolds to its options that are not parameters, its parameters, and its own source
// redshift. Its eye hides it in the picture alone.
export function LensPiece({
  piece,
  taken,
  path,
  colour,
  defs,
  own,
  params,
  properties,
  field,
  lensSource,
  view,
  onChange,
  onSet,
  onRename,
  onDuplicate,
  onRemove,
}: {
  piece: Options;
  // The names that it cannot have, of the others
  taken: string[];
  path: (string | number)[];
  colour: string;
  // The library's schema; undefined: not read yet
  defs: Defs | undefined;
  // Its parameters, those of all the pieces, and the properties of these
  own: LensParameter[];
  params: LensParameter[];
  properties: Options;
  // How far the picture reaches from the origin (arcsec)
  field: number;
  // The source redshift of the lens, as given
  lensSource: unknown;
  view: PiecesView;
  onChange: (piece: Options) => void;
  onSet: (param: LensParameter, property: unknown) => void;
  onRename: (name: string) => void;
  onDuplicate: () => void;
  onRemove: () => void;
}) {
  const name = pieceName(piece);
  const isOpen = view.open.isOpen(name);
  const isHidden = view.hidden.has(name);
  // Not while the blocks that they can name are being read
  const hasOptions = useContext(OptionsContext) !== null;
  const source = typeof piece.source_redshift === 'number' ? piece.source_redshift : null;
  return (
    <Piece colour={colour}>
      <ProblemField path={path} label={name}>
        <PieceHead
          kind="piece"
          name={name}
          type={typeText(defs, piece)}
          about={own
            .map((param) => `${titleOfParam(param)} ${propertyText(param, properties)}`)
            .join(' · ')}
          badge={source !== null && `source at z ${redshiftText(source)}`}
          badgeTitle="Its own source redshift, not that of the lens"
          open={isOpen}
          selected={name === view.selected}
          hidden={isHidden}
          onFold={() => view.open.toggle(name)}
          onSelect={() => view.select(name)}
          onRename={onRename}
          taken={taken}
          eye={<EyeButton what="the piece" isHidden={isHidden} onClick={() => view.hide(name)} />}
          menu={[
            {
              label: view.isAlone(name)
                ? 'Show all in the picture'
                : 'Show it alone in the picture',
              onClick: () => view.showAlone(name),
            },
            { label: 'Duplicate', onClick: onDuplicate },
            { label: 'Remove', onClick: onRemove },
          ]}
          menuTitle="Rename, show alone, duplicate, remove"
        />
      </ProblemField>
      {isOpen && (
        <PieceBody>
          {hasOptions && <PieceOptions piece={piece} path={path} areNeeded onChange={onChange} />}
          {piece.type === 'mass' && <Note small>Its parameters are those of its galaxy</Note>}
          {own.map((param) => (
            <SettingRow
              key={param.name}
              param={param}
              title={titleOfParam(param)}
              params={params}
              properties={properties}
              field={field}
              onSet={(property) => onSet(param, property)}
            />
          ))}
          {canBeQuoted(defs, String(piece.type)) && (
            <SourceRow
              own={piece.source_redshift ?? undefined}
              lens={typeof lensSource === 'number' ? lensSource : null}
              onChange={(next) => onChange(withKey(piece, 'source_redshift', next))}
            />
          )}
          {hasOptions && (
            <PieceOptions piece={piece} path={path} areNeeded={false} onChange={onChange} />
          )}
        </PieceBody>
      )}
    </Piece>
  );
}

// The options of a piece that have their place elsewhere: on its line, or in a row of
// their own
const APART = ['type', 'name', 'source_redshift'];

// The options of a piece that are not parameters: those it needs, e.g. the galaxy whose
// mass it is, over its parameters, or the others, e.g. the orders of multipoles, under them
function PieceOptions({
  piece,
  path,
  areNeeded,
  onChange,
}: {
  piece: Options;
  path: (string | number)[];
  areNeeded: boolean;
  onChange: (piece: Options) => void;
}) {
  const { defs } = useOptionsScope();
  const { form } = formsOf(defs, 'lens_piece', piece);
  if (!form) return null;
  const needed = requiredOf(form);
  const keys = Object.keys(propertiesOf(form)).filter(
    (key) => !APART.includes(key) && needed.includes(key) === areNeeded,
  );
  return <OptionRows node={form} keys={keys} value={piece} path={path} onChange={onChange} />;
}

// The source redshift of a piece: its own, or that of the lens, shown faint until one is
// set
const SourceRow = ({
  own,
  lens,
  onChange,
}: {
  // Undefined: none of its own
  own: unknown;
  lens: number | null;
  // undefined: that of the lens again
  onChange: (value: number | undefined) => void;
}) => (
  <Row
    label="Source redshift"
    about="The redshift of the source its strength is quoted for: by default, that of the lens"
    control={
      <>
        <NumberInput
          value={own}
          label="The source redshift of the piece"
          placeholder={lens === null ? 'needed' : redshiftText(lens)}
          valid={(value) => Number.isFinite(value) && value > 0}
          onChange={onChange}
          onClear={() => onChange(undefined)}
        />
        {own !== undefined && (
          <IconButton
            size="row"
            title={`Back to that of the lens${lens === null ? '' : `, ${redshiftText(lens)}`}`}
            label="Back to the source redshift of the lens"
            onClick={() => onChange(undefined)}
          >
            ↺
          </IconButton>
        )}
      </>
    }
  />
);

// Whether the strength of a piece of a type is quoted for a source: it has the option
function canBeQuoted(defs: Defs | undefined, type: string): boolean {
  if (!defs) return false;
  const member = membersOf(defs.lens_piece ?? {}, defs).find((each) => typeOf(each) === type);
  return 'source_redshift' in propertiesOf(member);
}

// The type of a piece in a few words, e.g. 'singular isothermal ellipsoid', and the
// galaxy whose mass it is
function typeText(defs: Defs | undefined, piece: Options): string {
  const title = inSentence(titleOf(defs, 'lens_piece', String(piece.type)));
  const type = title.replace(/ \([A-Z]+\)$/, '');
  if (piece.type !== 'mass') return type;
  return `${type}, ${typeof piece.galaxy === 'string' ? piece.galaxy : 'none chosen'}`;
}

const titleOfParam = ({ title, key }: LensParameter) => title ?? key;

const redshiftText = (redshift: number) => significant(redshift, 6);
