// The screen of a lens of the project: a bending of the light of the galaxies behind it,
// at a redshift, made of pieces, e.g. an SIE and a shear, or the mass of a galaxy. Its
// sheet has the path of the light with the redshifts, and its pieces with their options
// and parameters, whose values are those of the params block of the same name, saved with
// it. Its picture shows what the lens makes of a source behind it.
import { useMemo } from 'react';
import { paramsByPiece, valueOf, type DescribedLens } from '@/entities/lens/params';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { useLensDescription } from '@/entities/lens/queries';
import { withKey, type Options } from '@/entities/library/schema';
import { naturalSpan } from '@/entities/parameter/ranges';
import { settingOf, withValues } from '@/entities/parameter/setting';
import { useProjectPath } from '@/entities/project/place';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { hasError, type Problem } from '@/shared/lib/problems';
import { useLast } from '@/shared/lib/useLast';
import { settled, snap } from '@/shared/lib/values';
import { pieceColour } from '@/shared/ui/sheet/Piece';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { dotOf, handlesOf } from './picture/handles';
import { LensPicture } from './picture/LensPicture';
import { LensBlock } from './sheet/LensBlock';
import { PiecesBlock } from './sheet/PiecesBlock';
import { useLensDraft } from './useLensDraft';
import { useLensPicture } from './useLensPicture';
import { usePiecesView } from './usePiecesView';

const NO_PROPERTIES: Options = {};

export function LensScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const draft = useLensDraft(project, name);
  const head = useBlockHead(project, 'lenses', name);
  const options = draft.value?.options;
  const properties = draft.value?.properties ?? NO_PROPERTIES;
  const pieces = useMemo(() => piecesOf(options ?? {}), [options]);
  const piecesView = usePiecesView(pieces.map(pieceName));

  // While the description of the options as they are comes, the problems are those of the
  // options before; and while they have an error, the parameters are the last known
  const { data, error, isPlaceholderData } = useLensDescription(
    options ? { project, content: options } : null,
  );
  const isFailing = hasError(data?.problems ?? []);
  const described = useMemo<DescribedLens | undefined>(
    () =>
      options && data && !isPlaceholderData && !isFailing
        ? { of: options, parameters: data.parameters }
        : undefined,
    [options, data, isPlaceholderData, isFailing],
  );
  const lastDescribed = useLast(described);
  const problems = useMemo<Problem[]>(
    () => [
      ...(data?.problems ?? []),
      ...(error ? [{ severity: 'error' as const, path: [], message: error.message }] : []),
    ],
    [data, error],
  );
  const byPiece = useMemo(() => paramsByPiece(pieces, lastDescribed), [pieces, lastDescribed]);
  const params = useMemo(() => [...byPiece.values()].flat(), [byPiece]);
  const drawing = useLensPicture({
    project,
    pieces,
    described,
    isFailing,
    properties,
    hidden: piecesView.hidden,
  });
  const { view, reach } = drawing;

  // What the picture has of each piece shown: the handles of the one selected, and a dot
  // at the centre of any other
  const { hidden } = piecesView;
  const selected =
    piecesView.selected !== null && !hidden.has(piecesView.selected) ? piecesView.selected : null;
  const valued = (piece: string) =>
    (byPiece.get(piece) ?? []).map((param) => ({
      param,
      value: valueOf(param, params, properties),
    }));
  const dots = pieces.flatMap((each, i) => {
    const piece = pieceName(each);
    if (piece === selected || hidden.has(piece)) return [];
    return dotOf(piece, valued(piece), pieceColour(i)) ?? [];
  });
  // A value that a handle sets is rounded as a drag of its slider is. One that follows an
  // expression has no slider, and no handle moves it.
  const setValue = (key: string, value: number) => {
    const param = params.find((each) => each.name === key);
    if (!param || !('values' in settingOf(properties, param))) return;
    const next = settled(snap(value, naturalSpan(param, value, reach)), param);
    if (next === null) return;
    draft.edit((now) => ({
      ...now,
      properties: withKey(now.properties, key, withValues(now.properties[key], param, [next])),
    }));
  };
  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={draft} menu={head.menu} />
        <ScreenState
          error={draft.error?.message}
          reading={!(draft.isRead && options) && 'the lens'}
        />
        {draft.isRead && options && (
          <SheetLayout
            sheet={
              <Sheet label="The lens">
                <LensBlock
                  options={options}
                  viewSource={view?.source_redshift ?? null}
                  onEdit={(change) =>
                    draft.edit((now) => ({ ...now, options: change(now.options) }))
                  }
                />
                <PiecesBlock
                  project={project}
                  draft={draft}
                  options={options}
                  properties={properties}
                  byPiece={byPiece}
                  params={params}
                  view={piecesView}
                  field={reach}
                />
              </Sheet>
            }
            picture={
              <LensPicture
                view={view}
                note={drawing.note}
                isLate={drawing.isLate}
                onZoom={drawing.zoom}
                onFit={drawing.fit}
                source={drawing.source}
                onSource={drawing.setSource}
                selected={selected}
                handles={selected === null ? null : handlesOf(valued(selected))}
                dots={dots}
                onPick={piecesView.show}
                onClearPick={piecesView.selectNone}
                onHandle={setValue}
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}
