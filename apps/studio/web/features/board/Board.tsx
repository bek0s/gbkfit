// A board: the pictures of how models compare with the data of an observation,
// as a fit evaluates them (see the server's /evaluations): of a fit,
// at the starts of a new run or at the best fit of one; of a comparison, the
// best fits of several runs. Its views, a tab each, are those of what is
// compared, then the others that its screen gives, e.g. the curves of the
// galaxies, and its texts, e.g. the log of a run, in the place of the pictures.
// Each view shows the data, the models and their residuals side by side; what
// the pointer is over reads in the bar at the foot of the page.
import { useMemo, useRef, type ReactNode } from 'react';
import { pixelsOf } from '@/entities/evaluation/items';
import { pixelRatio, skyFrameOf } from '@/shared/lib/sky';
import { useZoom } from '@/shared/map/useZoom';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Empty } from '@/shared/ui/state/Empty';
import { BeforeError } from '@/shared/ui/view/FigureTitle';
import { Picture } from '@/shared/ui/view/Picture';
import { type PictureText, type ViewItem, ViewTabs } from '@/shared/ui/view/ViewTabs';
import { Alerts } from './Alerts';
import styles from './Board.module.css';
import { boardKindOf, mapItemOf, type BoardModel, type BoardKind } from './models';
import { marksOf, type BoardState, type BoardMarks, type BoardView, type ViewProps } from './state';
import { BoardTools } from './tools';
import { useExports } from './useExports';
import { CubeView } from './views/CubeView';
import { CutsView } from './views/CutsView';
import { MapsView } from './views/MapsView';
import { MomentsView } from './views/MomentsView';
import { RegionsView } from './views/RegionsView';
import { SlitView } from './views/SlitView';

interface ObservationView extends ViewItem<BoardView> {
  Pictures: (props: ViewProps) => ReactNode;
}

// The views of each kind of observation
const VIEWS: Record<BoardKind, ObservationView[]> = {
  cube: [
    { value: 'cube', label: 'Cube', Pictures: CubeView },
    { value: 'pv', label: 'PV', Pictures: CutsView },
    { value: 'moments', label: 'Moments', Pictures: MomentsView },
  ],
  maps: [{ value: 'maps', label: 'Maps', Pictures: MapsView }],
  slit: [{ value: 'slit', label: 'Slit', Pictures: SlitView }],
  regions: [{ value: 'regions', label: 'Regions', Pictures: RegionsView }],
};

// A view that the screen of a board gives, which draws its bar (see BoardBar)
// and its body
export interface OwnView extends ViewItem<BoardView> {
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
  isLate = false,
  lateness,
  empty,
}: {
  label: string;
  // What the observation is, known before its models are (null: not known)
  kind: BoardKind | null;
  models: BoardModel[];
  // Whether the models are of several runs, not one and a part of it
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
  // Whether that takes so long that they are seen to be of before
  isLate?: boolean;
  // Why its models are of before the last change (none: they are not)
  lateness?: string;
  // What shows in place of the pictures without any (e.g. what failed)
  empty: ReactNode;
}) {
  const shownKind = models.length ? boardKindOf(models[0]) : kind;
  const views = useMemo(() => [...(shownKind ? VIEWS[shownKind] : []), ...own], [shownKind, own]);
  const view = views.find(({ value }) => value === state.view) ?? views[0];
  // Without a view, its last text, e.g. the log of a run that failed
  const text =
    texts.find(({ key }) => key === state.text) ?? (views.length === 0 ? texts.at(-1) : undefined);
  const isOwn = view !== undefined && 'content' in view;
  const change = (next: Partial<BoardState>) => onState((s) => ({ ...s, ...next }));
  const onMarks = (next: Partial<BoardMarks>) =>
    onState((s) => ({ ...s, marks: { ...s.marks, [of]: { ...marksOf(s, of), ...next } } }));
  const pictures = useRef<HTMLDivElement>(null);
  const { entries, failed } = useExports({ name, view: view?.value, pictures, models });
  const undrawn = models.length > 0 && shownKind === null && models[0].evaluated.observation_type;
  return (
    <Picture
      label={label}
      className={styles.board}
      stale={(isLate || lateness !== undefined) && !isOwn && !text}
    >
      {(views.length > 0 || texts.length > 0) && (
        <ViewTabs
          label={label}
          items={views}
          value={view?.value}
          onChange={(next) => change({ view: next, text: null })}
          texts={texts}
          text={text?.key ?? null}
          onText={(key) => change({ text: key })}
        />
      )}
      {/* (with nothing shown yet, what is in its place says it) */}
      {isBusy
        ? models.length > 0 && <span className={styles.busy}>evaluating…</span>
        : lateness && (
            <span className={styles.busy}>
              <BeforeError why={lateness} />
            </span>
          )}
      {text ? (
        <div className={styles.text}>{text.content}</div>
      ) : (
        <>
          <Alerts
            lines={[
              ...(undrawn ? [`Not drawn yet: ${undrawn.replaceAll('_', ' ')}`] : []),
              ...alerts,
              ...(failed ? [`Not saved: ${failed}`] : []),
            ]}
          />
          <BoardTools.Provider value={{ first, pictures, exports: [...entries, ...exports] }}>
            {view && 'content' in view ? (
              view.content
            ) : models.length && view ? (
              <ObservationPictures
                key={of}
                Pictures={view.Pictures}
                models={models}
                several={several}
                state={state}
                onState={change}
                marks={marksOf(state, of)}
                onMarks={onMarks}
              />
            ) : (
              <Empty>{empty}</Empty>
            )}
          </BoardTools.Provider>
        </>
      )}
    </Picture>
  );
}

// A view of the observation of a board. The maps of the sky of all of them show
// the same field.
function ObservationPictures({
  Pictures,
  ...props
}: Omit<ViewProps, 'field'> & Pick<ObservationView, 'Pictures'>) {
  const [first] = props.models;
  const [nx, ny] = pixelsOf(mapItemOf(first));
  const frame = skyFrameOf(first.evaluated.sky);
  const zoom = useZoom(nx, ny, pixelRatio(frame), {
    view: props.marks.zoom,
    onView: (zoom) => props.onMarks({ zoom }),
  });
  return <Pictures {...props} field={{ frame, zoom }} />;
}
