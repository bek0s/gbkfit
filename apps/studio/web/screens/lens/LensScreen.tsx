// The screen of a lens. A lens has a redshift and bends the light of the galaxies behind it. It is
// made of pieces, e.g. an SIE and a shear, or the mass of a galaxy. The sheet has the path of the
// light with the redshifts, and the pieces with their options and parameters. The values of the
// parameters are in the params piece with the same name, which is saved together with the lens. The
// picture shows the images of a source behind the lens.
import { useMemo } from 'react';
import { paramsByPiece, valueOf, type DescribedLens } from '@/entities/lens/params';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { useLensDescription } from '@/entities/lens/queries';
import { useProjectPath } from '@/entities/location/pageLocation';
import { naturalSpan } from '@/entities/parameter/ranges';
import { settingOf, withValues } from '@/entities/parameter/setting';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { partColour } from '@/shared/design/palette';
import { withKey, type Options } from '@/shared/lib/options';
import { hasError } from '@/shared/lib/problems';
import { useLast } from '@/shared/lib/useLast';
import { settled, snap } from '@/shared/lib/values';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { dotOf, handlesOf } from './picture/handles';
import { LensPicture } from './picture/LensPicture';
import { LightPathSection } from './sheet/LightPathSection';
import { PiecesSection } from './sheet/PiecesSection';
import { useLensDraft } from './useLensDraft';
import { useLensPicture } from './useLensPicture';
import { usePiecesView } from './usePiecesView';

const NO_PROPERTIES: Options = {};

export function LensScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const draft = useLensDraft(project, name);
  const head = usePieceHead(project, 'lenses', name);
  const options = draft.value?.options;
  const properties = draft.value?.properties ?? NO_PROPERTIES;
  const pieces = useMemo(() => piecesOf(options ?? {}), [options]);
  const piecesView = usePiecesView(name, pieces.map(pieceName));

  // Until new options are described, the problems are those of the options before. While the
  // options have an error, the parameters are the last known ones.
  const { data, isCurrent, problems } = useLensDescription(
    options ? { project, content: options } : null,
  );
  const isFailing = hasError(problems);
  const described = useMemo<DescribedLens | undefined>(
    () =>
      options && data && isCurrent && !isFailing
        ? { of: options, parameters: data.parameters }
        : undefined,
    [options, data, isCurrent, isFailing],
  );
  const lastDescribed = useLast(described);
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
  const allProblems = useMemo(
    () => [...problems, ...drawing.problems],
    [problems, drawing.problems],
  );

  // The picture has handles for the selected piece, and a dot at the centre of each other piece
  // that is shown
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
    return dotOf(piece, valued(piece), partColour(i)) ?? [];
  });
  // A value that is set by a handle is rounded in the same way as by a slider. A parameter that
  // follows an expression has no slider, and a handle does not change it.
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
    <ProblemsProvider problems={allProblems}>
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
                <LightPathSection
                  options={options}
                  viewSource={view?.source_redshift ?? null}
                  onEdit={(change) =>
                    draft.edit((now) => ({ ...now, options: change(now.options) }))
                  }
                />
                <PiecesSection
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
