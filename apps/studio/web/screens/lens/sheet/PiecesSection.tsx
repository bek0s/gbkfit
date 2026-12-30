import {
  withoutLensPiece,
  withPiece,
  withPieceAdded,
  withPieceCopied,
  withPieceRenamed,
} from '@/entities/lens/edits';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { typesOf } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import { useProject } from '@/entities/project/queries';
import { OptionsContext } from '@/features/options/context';
import { ModelParts } from '@/features/parts/ModelParts';
import { partColour } from '@/shared/design/palette';
import { freeName } from '@/shared/lib/freeName';
import { withKey, type Options } from '@/shared/lib/options';
import { AddMenu } from '@/shared/ui/sheet/AddMenu';
import { useProblemReveal } from '@/shared/ui/state/ProblemsProvider';
import type { LensDraft } from '../useLensDraft';
import type { PiecesView } from '../usePiecesView';
import { LensPiece } from './LensPiece';

// The section with the pieces of a lens, e.g. an SIE and a shear, or the mass of a galaxy. If a
// piece is renamed, copied or removed, the same is done with the properties of its parameters.
export function PiecesSection({
  project,
  draft: { defs, edit },
  options,
  properties,
  byPiece,
  params,
  view,
  field,
}: {
  project: string;
  draft: LensDraft;
  options: Options;
  properties: Options;
  // The parameters of each piece, by its name
  byPiece: Map<string, Param[]>;
  // The parameters of all pieces
  params: Param[];
  view: PiecesView;
  // How far the picture reaches from the origin (arcsec)
  field: number;
}) {
  const pieceNames = useProject(project).data?.names;
  const pieces = piecesOf(options);
  const names = pieces.map(pieceName);
  const paramsOf = (name: string) => byPiece.get(name) ?? [];
  useProblemReveal(([list, i]) => {
    if (list === 'pieces' && typeof i === 'number' && i < names.length) view.open.show(names[i]);
  });
  const add = (type: string) => {
    edit((now) => ({ ...now, options: withPieceAdded(now.options, type).options }));
    view.show(withPieceAdded(options, type).name);
  };
  const rename = (from: string, to: string) => {
    edit((now) => withPieceRenamed(now, from, to, paramsOf(from)));
    view.rename(from, to);
  };
  const duplicate = (name: string) => {
    const copy = freeName(`${name}_copy`, names);
    edit((now) => withPieceCopied(now, name, copy, paramsOf(name)));
    view.show(copy);
  };
  const remove = (name: string) => {
    edit((now) => withoutLensPiece(now, name, paramsOf(name)));
    view.forget(name);
  };
  return (
    <OptionsContext value={defs && pieceNames ? { defs, pieces: pieceNames } : null}>
      <ModelParts
        title="Pieces"
        path={['pieces']}
        what="piece"
        keys={names}
        open={view.open}
        add={
          <AddMenu
            label="Add a piece"
            entries={typesOf(defs, 'lens_piece').map(({ value, label, description }) => ({
              label,
              description,
              onClick: () => add(value),
            }))}
          />
        }
        none="No pieces yet"
      >
        {pieces.map((piece, i) => {
          const name = names[i];
          return (
            <LensPiece
              key={i}
              piece={piece}
              taken={names.filter((other) => other !== name)}
              path={['pieces', i]}
              colour={partColour(i)}
              defs={defs}
              own={paramsOf(name)}
              params={params}
              properties={properties}
              field={field}
              lensSource={options.source_redshift}
              view={view}
              onChange={(next) =>
                edit((now) => ({ ...now, options: withPiece(now.options, name, next) }))
              }
              onSet={(param, property) =>
                edit((now) => ({
                  ...now,
                  properties: withKey(now.properties, param.name, property),
                }))
              }
              onRename={(to) => rename(name, to)}
              onDuplicate={() => duplicate(name)}
              onRemove={() => remove(name)}
            />
          );
        })}
      </ModelParts>
    </OptionsContext>
  );
}
