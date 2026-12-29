import {
  withoutPiece,
  withPiece,
  withPieceAdded,
  withPieceCopied,
  withPieceRenamed,
} from '@/entities/lens/edits';
import { valueOf } from '@/entities/lens/params';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { freshName, typesOf, withKey, type Options } from '@/entities/library/schema';
import { withValues } from '@/entities/parameter/setting';
import { useProject } from '@/entities/project/queries';
import { OptionsContext } from '@/features/options/context';
import type { LensParameter } from '@/shared/api/contract';
import { AddMenu } from '@/shared/ui/sheet/AddMenu';
import { FoldAll } from '@/shared/ui/sheet/FoldAll';
import { pieceColour, Pieces } from '@/shared/ui/sheet/Piece';
import { SheetBlock, SheetHead } from '@/shared/ui/sheet/SheetBlock';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import type { LensDraft } from '../useLensDraft';
import type { PiecesView } from '../usePiecesView';
import { LensPiece } from './LensPiece';

// The pieces of a lens, e.g. an SIE and a shear, or the mass of a galaxy. An edit of one
// takes the properties of its parameters with it.
export function PiecesBlock({
  project,
  draft: { defs, edit },
  options,
  properties,
  byPiece,
  view,
  field,
}: {
  project: string;
  draft: LensDraft;
  options: Options;
  properties: Options;
  // The parameters of each piece, by its name
  byPiece: Map<string, LensParameter[]>;
  view: PiecesView;
  // How far the picture reaches from the origin (arcsec)
  field: number;
}) {
  const blocks = useProject(project).data?.names;
  const pieces = piecesOf(options);
  const names = pieces.map(pieceName);
  const paramsOf = (name: string) => byPiece.get(name) ?? [];
  const add = (type: string) => {
    edit((now) => ({ ...now, options: withPieceAdded(now.options, type).options }));
    view.show(withPieceAdded(options, type).name);
  };
  const rename = (from: string, to: string) => {
    if (!to || names.includes(to)) return;
    edit((now) => withPieceRenamed(now, from, to, paramsOf(from)));
    view.rename(from, to);
  };
  const duplicate = (name: string) => {
    const copy = freshName(names, `${name}_copy`);
    edit((now) => withPieceCopied(now, name, copy, paramsOf(name)));
    view.show(copy);
  };
  const remove = (name: string) => {
    edit((now) => withoutPiece(now, name, paramsOf(name)));
    view.rename(name, null);
  };
  return (
    <OptionsContext value={defs && blocks ? { defs, blocks } : null}>
      <SheetBlock>
        <ProblemField path={['pieces']} label="Pieces">
          <SheetHead
            note={pieces.length}
            actions={
              <>
                <FoldAll
                  what="piece"
                  canUnfold={!names.every((name) => view.open.has(name))}
                  canFold={names.some((name) => view.open.has(name))}
                  onUnfold={() => view.foldAll(true)}
                  onFold={() => view.foldAll(false)}
                />
                <AddMenu
                  label="Add a piece"
                  entries={typesOf(defs, 'lens_piece').map(({ value, label, description }) => ({
                    label,
                    description,
                    onClick: () => add(value),
                  }))}
                />
              </>
            }
          >
            Pieces
          </SheetHead>
        </ProblemField>
        {pieces.length === 0 && <Note small>No pieces yet</Note>}
        <Pieces>
          {pieces.map((piece, i) => {
            const name = names[i];
            return (
              <LensPiece
                key={i}
                piece={piece}
                path={['pieces', i]}
                colour={pieceColour(i)}
                defs={defs}
                params={paramsOf(name).map((param) => ({
                  param,
                  value: valueOf(param, properties),
                }))}
                field={field}
                lensSource={options.source_redshift}
                view={view}
                onChange={(next) =>
                  edit((now) => ({ ...now, options: withPiece(now.options, name, next) }))
                }
                onValue={(param, value) =>
                  edit((now) => ({
                    ...now,
                    properties: withKey(
                      now.properties,
                      param.name,
                      withValues(now.properties[param.name], param, [value]),
                    ),
                  }))
                }
                onRename={(to) => rename(name, to)}
                onDuplicate={() => duplicate(name)}
                onRemove={() => remove(name)}
              />
            );
          })}
        </Pieces>
      </SheetBlock>
    </OptionsContext>
  );
}
