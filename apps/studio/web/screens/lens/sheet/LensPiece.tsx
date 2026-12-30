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
import { valuePath, type Param } from '@/entities/parameter/param';
import { propertyText } from '@/entities/parameter/text';
import { OptionsContext, useOptionsScope } from '@/features/options/context';
import { OptionRows } from '@/features/options/OptionRow';
import { SettingRow } from '@/features/parameters/SettingRow';
import { inSentence, significant } from '@/shared/lib/format';
import { withKey, type Options } from '@/shared/lib/options';
import { EyeButton } from '@/shared/ui/button/EyeButton';
import { IconButton } from '@/shared/ui/button/IconButton';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Part, PartBody, PartHead } from '@/shared/ui/sheet/Part';
import { Row } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import type { PiecesView } from '../usePiecesView';

// A piece of a lens in the sheet. A click on its line selects the piece, which then has handles in
// the picture, and unfolds its options, its parameters and its source redshift. The eye hides the
// piece in the picture, and does not change the lens.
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
  // The names of the other pieces, which this piece cannot have
  taken: string[];
  path: (string | number)[];
  colour: string;
  // The library's schema; undefined until it is read
  defs: Defs | undefined;
  // The parameters of this piece, the parameters of all pieces, and the properties of all these
  // parameters
  own: Param[];
  params: Param[];
  properties: Options;
  // How far the picture reaches from the origin (arcsec)
  field: number;
  // The option `source_redshift` of the lens
  lensSource: unknown;
  view: PiecesView;
  onChange: (piece: Options) => void;
  onSet: (param: Param, property: unknown) => void;
  onRename: (name: string) => void;
  onDuplicate: () => void;
  onRemove: () => void;
}) {
  const name = pieceName(piece);
  const isOpen = view.open.isOpen(name);
  const isHidden = view.hidden.has(name);
  // The options need the names of the pieces of the project, which may still be read
  const hasOptions = useContext(OptionsContext) !== null;
  const source = typeof piece.source_redshift === 'number' ? piece.source_redshift : null;
  return (
    <Part colour={colour}>
      <ProblemField path={path} label={name}>
        <PartHead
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
        <PartBody>
          {hasOptions && (
            <LensPieceOptions piece={piece} path={path} areNeeded onChange={onChange} />
          )}
          {piece.type === 'mass' && <Note small>Its parameters are those of its galaxy</Note>}
          {own.map((param) => (
            <ProblemField key={param.name} path={valuePath(param)} label={titleOfParam(param)}>
              <SettingRow
                param={param}
                title={titleOfParam(param)}
                params={params}
                properties={properties}
                field={field}
                onSet={(property) => onSet(param, property)}
              />
            </ProblemField>
          ))}
          {canBeQuoted(defs, String(piece.type)) && (
            <SourceRow
              own={piece.source_redshift ?? undefined}
              lens={typeof lensSource === 'number' ? lensSource : null}
              onChange={(next) => onChange(withKey(piece, 'source_redshift', next))}
            />
          )}
          {hasOptions && (
            <LensPieceOptions piece={piece} path={path} areNeeded={false} onChange={onChange} />
          )}
        </PartBody>
      )}
    </Part>
  );
}

// The options that are shown elsewhere, on the line of the piece or in a row of their own
const APART = ['type', 'name', 'source_redshift'];

// The options of a piece, without its parameters. The options that the piece needs are over the
// parameters, e.g. the galaxy that gives the mass. The other options are under the parameters, e.g.
// the orders of multipoles.
function LensPieceOptions({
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

// The source redshift of a piece. If the piece has none of its own, that of the lens is used, and
// is shown as the placeholder.
const SourceRow = ({
  own,
  lens,
  onChange,
}: {
  // undefined if the piece has no source redshift of its own
  own: unknown;
  lens: number | null;
  // Called with undefined to use the source redshift of the lens again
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

// Whether the strength of a type of piece is given for a source, i.e. whether the type has the
// option `source_redshift`
function canBeQuoted(defs: Defs | undefined, type: string): boolean {
  if (!defs) return false;
  const member = membersOf(defs.lens_piece ?? {}, defs).find((each) => typeOf(each) === type);
  return 'source_redshift' in propertiesOf(member);
}

// The type of a piece in a few words, e.g. 'singular isothermal ellipsoid'. The type `mass` also
// has the name of the galaxy that gives the mass.
function typeText(defs: Defs | undefined, piece: Options): string {
  const title = inSentence(titleOf(defs, 'lens_piece', String(piece.type)));
  const type = title.replace(/ \([A-Z]+\)$/, '');
  if (piece.type !== 'mass') return type;
  return `${type}, ${typeof piece.galaxy === 'string' ? piece.galaxy : 'none chosen'}`;
}

const titleOfParam = ({ title, key }: Param) => title ?? key;

const redshiftText = (redshift: number) => significant(redshift, 6);
