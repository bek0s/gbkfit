// A board: the pictures of how models compare with the data of an
// observation, as a fit evaluates them (see the server's
// /views/setup-observed): of a fit, at the starts of a new run or at the
// best fit of one; of a comparison, the best fits of several runs. Its
// views, a tab each, are those of what is compared: a cube, its channels
// with the spectrum of the galaxy, cuts along the axes of the model (PV)
// and moments; moment maps or an image, their maps; the spectra of a slit,
// along it; those of regions, a plot of each; then the others that its
// screen gives (e.g. the curves of the galaxies), and its texts (e.g. the
// log of a run), in the place of the pictures. Each view shows the data,
// the models and their residuals side by side; the data and the models
// share a colour bar, the residuals have their own, in σ (see
// ResidualBar). What the pointer is over reads in the bar at the foot of
// the page: the data (± σ), each model and its residual. Export saves the
// view as a figure on white (see export.ts), the models as the observation
// records them (FITS), and what its screen adds.
import { useMemo, useRef, useState, type ReactNode } from 'react';
import { useReadModel } from '@/shared/api/queries';
import { pixelRatio } from '@/shared/lib/sky';
import { useZoom } from '@/shared/map/MapView';
import type { MenuEntry } from '@/shared/ui/overlay/overlays';
import {
  BeforeError,
  Picture,
  type PictureText,
  type ViewItem,
  ViewTabs,
} from '@/shared/ui/view/views';
import { CubeView } from './CubeView';
import { PVView, SlitView } from './CutViews';
import { MapsView, MomentsView } from './MapViews';
import { frameIn, kindOf, mapOf, type BoardModel, type Kind } from './model';
import {
  Alerts,
  BoardTools,
  marksOf,
  type BoardState,
  type Marks,
  type View,
  type ViewProps,
} from './parts';
import { RegionsView } from './RegionsView';

// The views of each kind of observation
const VIEWS: Record<Kind, ViewItem<View>[]> = {
  cube: [
    { value: 'cube', label: 'Cube' },
    { value: 'pv', label: 'PV' },
    { value: 'moments', label: 'Moments' },
  ],
  maps: [{ value: 'maps', label: 'Maps' }],
  slit: [{ value: 'slit', label: 'Slit' }],
  regions: [{ value: 'regions', label: 'Regions' }],
};

const PICTURES: Partial<Record<View, (props: ViewProps) => ReactNode>> = {
  cube: CubeView,
  pv: PVView,
  moments: MomentsView,
  maps: MapsView,
  slit: SlitView,
  regions: RegionsView,
};

// A view that the screen of a board gives, which draws its bar (see
// BoardBar) and its body
export interface OwnView extends ViewItem<View> {
  content: ReactNode;
}

export function Board({
  label,
  kind,
  models,
  several = false,
  state,
  onState,
  of,
  name,
  first,
  own = [],
  texts = [],
  exports = [],
  alerts = [],
  isBusy = false,
  lateness,
  empty,
}: {
  label: string;
  // What the observation is, known before its models are (null: not known)
  kind: Kind | null;
  models: BoardModel[];
  // Whether the models are of several runs (not one and a part of it)
  several?: boolean;
  state: BoardState;
  onState: (change: (state: BoardState) => BoardState) => void;
  // The observation: the key of what is marked of it
  of: string;
  // What the files it saves are named after
  name: string;
  // The tools that come first in the bar of every view of an observation
  first?: ReactNode;
  own?: OwnView[];
  texts?: PictureText[];
  // What it exports besides its view and its models
  exports?: MenuEntry[];
  // What is wrong with what is shown
  alerts?: string[];
  // Whether its models are being evaluated (again)
  isBusy?: boolean;
  // Why its models are of before the last change (none: they are not)
  lateness?: string;
  // What shows in place of the pictures without any (e.g. what failed)
  empty: ReactNode;
}) {
  const body = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const shownKind = models.length ? kindOf(models[0]) : kind;
  const views = useMemo(() => [...(shownKind ? VIEWS[shownKind] : []), ...own], [shownKind, own]);
  const view = views.find(({ value }) => value === state.view)?.value ?? views[0]?.value;
  // (without a view, its last text, e.g. the log of a run that failed)
  const text =
    texts.find(({ key }) => key === state.text) ?? (views.length === 0 ? texts.at(-1) : undefined);
  const change = (next: Partial<BoardState>) => onState((s) => ({ ...s, ...next }));
  const onMarks = (next: Partial<Marks>) =>
    onState((s) => ({ ...s, marks: { ...s.marks, [of]: { ...marksOf(s, of), ...next } } }));
  const fileName = (...parts: (string | null | undefined)[]) =>
    [name, ...parts]
      .filter(Boolean)
      .join('-')
      .replace(/[^\w.-]+/g, '_');
  const saving = (what: () => Promise<void>) => () => {
    setFailed(null);
    what().catch((error) => setFailed(error instanceof Error ? error.message : String(error)));
  };
  // (the code of the export is read as it is first wanted)
  const picture = (format: 'png' | 'pdf') =>
    saving(async () => {
      const { savePdf, savePng } = await import('@/shared/figure/export');
      if (body.current) await (format === 'png' ? savePng : savePdf)(body.current, fileName(view));
    });
  const readModel = useReadModel();
  // (the model of each item of each model, as the observation records it)
  const saveModels = saving(async () => {
    const { save } = await import('@/shared/lib/save');
    for (const model of models) {
      for (const item of model.items) {
        save(
          await readModel(item.model.path),
          `${fileName(models.length > 1 ? model.name : null, 'model', model.items.length > 1 ? item.item : null)}.fits`,
        );
      }
    }
  });
  const tools = {
    first,
    body,
    entries: [
      { label: 'View as PNG', onClick: picture('png') },
      { label: 'View as PDF', onClick: picture('pdf') },
      ...(models.length
        ? [{ label: models.length > 1 ? 'Models as FITS' : 'Model as FITS', onClick: saveModels }]
        : []),
      ...exports,
    ],
  };
  const mine = own.find(({ value }) => value === view);
  return (
    <Picture label={label} className="board" isStale={lateness !== undefined && !mine && !text}>
      {(views.length > 0 || texts.length > 0) && (
        <ViewTabs
          label={label}
          items={views}
          value={view}
          onChange={(next) => change({ view: next, text: null })}
          texts={texts}
          text={text?.key ?? null}
          onText={(key) => change({ text: key })}
        />
      )}
      {/* (with nothing shown yet, what is in its place says it) */}
      {isBusy
        ? models.length > 0 && <span className="board-busy">evaluating…</span>
        : lateness && (
            <span className="board-busy">
              <BeforeError why={lateness} />
            </span>
          )}
      {text ? (
        <div className="board-text">{text.content}</div>
      ) : (
        <>
          <Alerts lines={[...alerts, ...(failed ? [`Not saved: ${failed}`] : [])]} />
          <BoardTools.Provider value={tools}>
            {mine ? (
              mine.content
            ) : models.length && view ? (
              <Views
                key={of}
                view={view}
                models={models}
                several={several}
                state={state}
                onState={change}
                marks={marksOf(state, of)}
                onMarks={onMarks}
              />
            ) : (
              <div className="board-empty">{empty}</div>
            )}
          </BoardTools.Provider>
        </>
      )}
    </Picture>
  );
}

// The views of the observation of a board, whose maps of the sky show the
// same field
function Views({ view, ...props }: Omit<ViewProps, 'field'> & { view: View }) {
  const { model } = mapOf(props.models[0]);
  const frame = frameIn(props.models[0].observed, model);
  const zoom = useZoom(model.shape[0], model.shape[1], pixelRatio(frame), {
    view: props.marks.zoom,
    onView: (zoom) => props.onMarks({ zoom }),
  });
  const Shown = PICTURES[view]!;
  return <Shown {...props} field={{ frame, zoom }} />;
}
