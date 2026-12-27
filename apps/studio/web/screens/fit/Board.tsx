// The board: how models compare with the data of an observation, as a fit
// evaluates them (see the server's /views/setup-observed): of a fit, its
// model through each of its observations (a tab each, with the reduced χ²
// of its data), at the starts of the next run or at the best fit of a run
// (see FitBoard); of a comparison, the best fits of several runs against
// one dataset (see ComparePicture). Its rows are the data, then for each
// model its model and its residuals (in its colour, if it has one); of a
// fit whose model has several parts (its galaxies and their components),
// one of them alone can be beside the data, as the observation sees it; its
// columns are where they are compared (channels, cuts or maps), the same
// in every view. A cube is compared in its channels (side by side, or the
// models' contours on the data), along its major and minor axes (PV),
// as global profiles and spectra of pixels (Spectra) and, for the eye
// only, as moment maps measured alike from the data and each model
// (Moments); moment maps and images as their maps, the spectra of a slit
// along it, and those of regions as plots (see BoardViews). The
// residuals are in σ on one scale for the whole board, −5 to +5σ, shown in
// its bar; the data and the models share the colours of the data; their
// bar and that of the residuals are under the grid. One cursor goes on
// every map of a view, and the readout says what is there: the data (± σ),
// each model and what it leaves. Display shows the residuals so, or the
// data minus the model, and each map in its own colours; Export saves the
// view as a figure on white (see boardExport), or the models as the
// observation records them (FITS).
import { createContext, useContext, useRef, useState, type Dispatch, type ReactNode, type RefObject, type SetStateAction } from 'react';
import { api, data } from '../../api/client';
import { useSchema, useSetupObserved, type SetupObserved } from '../../api/queries';
import { significant } from '../../components/format';
import { DropMenu } from '../../components/ui/overlays';
import { Segments } from '../../components/ui/inputs';
import { titled, type Defs } from '../../components/schema';
import { useLast } from '../../components/useLast';
import { NO_MARKS, type BoardModel, type ItemArrays, type Marks, type ResidualMode, type Size, type ViewProps } from './BoardParts';
import { ChannelsView, MapsView, MomentsView, PVView, RegionsView, SlitView, SpectraView } from './BoardViews';
import type { Options } from './recipe';

// The views of a cube
export type CubeView = 'channels' | 'pv' | 'spectra' | 'moments';

const CUBE_VIEWS: { value: CubeView; label: string }[] = [
  { value: 'channels', label: 'Channels' },
  { value: 'pv', label: 'PV' },
  { value: 'spectra', label: 'Spectra' },
  { value: 'moments', label: 'Moments' },
];

// What the models of a board are compared in: a cube, the spectra of
// regions or of a slit, or maps
type Kind = 'cube' | 'regions' | 'slit' | 'maps';

function kindOfModels(models: BoardModel[]): Kind {
  const { observed, items } = models[0];
  if (observed.type === 'region_spectra') return 'regions';
  if (observed.type === 'slit_spectra') return 'slit';
  return items.some((item) => item.model.shape[2] > 1) ? 'cube' : 'maps';
}

// (what the bar of a view of each says, where a cube has its views)
const SHOWN: Record<Exclude<Kind, 'cube'>, string> = {
  regions: 'The spectrum of each region, with its errors.',
  slit: 'The spectra along the slit.',
  maps: 'Its maps, with their errors.',
};

// What a board shows, as its tools set it: the size of its maps, whether
// its residuals and how, whether each map has colours of its own, and
// whether the cursor is on every map of a view; with the body of the view
// shown (what its pictures are of) and what failed to be saved
export interface BoardDisplay {
  size: Size;
  setSize: (size: Size) => void;
  residuals: boolean;
  setResiduals: (shown: boolean) => void;
  mode: ResidualMode;
  setMode: (mode: ResidualMode) => void;
  own: boolean;
  setOwn: (own: boolean) => void;
  linked: boolean;
  setLinked: (linked: boolean) => void;
  view: RefObject<HTMLDivElement | null>;
  failed: string | null;
  setFailed: (failed: string | null) => void;
}

export function useBoardDisplay(): BoardDisplay {
  const [size, setSize] = useState<Size>('m');
  const [residuals, setResiduals] = useState(true);
  const [mode, setMode] = useState<ResidualMode>('sigma');
  const [own, setOwn] = useState(false);
  const [linked, setLinked] = useState(true);
  const [failed, setFailed] = useState<string | null>(null);
  const view = useRef<HTMLDivElement>(null);
  return { size, setSize, residuals, setResiduals, mode, setMode, own, setOwn, linked, setLinked, view, failed, setFailed };
}

// The tools of a board: Linked cursor, Display, and Export, of its view
// shown and of its models (the files saved named after the board, and
// each model, if several, and the view), after its own, if any
export function BoardTools({ display, models, name, view, children }: { display: BoardDisplay; models: BoardModel[]; name: string; view: CubeView; children?: ReactNode }) {
  const { size, setSize, residuals, setResiduals, mode, setMode, own, setOwn, linked, setLinked, setFailed } = display;
  const fileName = (...parts: (string | null)[]) => [name, ...parts].filter(Boolean).join('-').replace(/[^\w.-]+/g, '_');
  const saving = async (what: () => Promise<void>) => {
    setFailed(null);
    try {
      await what();
    } catch (error) {
      setFailed(error instanceof Error ? error.message : String(error));
    }
  };
  // (the picture of the view shown, its body, as a PNG or a PDF; the code
  // of the export is read as it is first wanted)
  const picture = (format: 'png' | 'pdf') => async () => {
    const body = display.view.current?.querySelector<HTMLElement>('.fx-bd-body');
    const kind = kindOfModels(models);
    const { savePdf, savePng } = await import('./boardExport');
    if (body) await (format === 'png' ? savePng : savePdf)(body, fileName(kind === 'cube' ? view : kind));
  };
  // (the model of each item of each model, as the observation records it)
  const saveModels = async () => {
    const { save } = await import('../../components/save');
    for (const model of models) {
      for (const item of model.items) {
        const blob = await data(api.GET('/api/v1/views/fits/{path}', { params: { path: { path: item.model.path }, query: { kind: 'model' } }, parseAs: 'blob' }));
        save(blob as Blob, `${fileName(models.length > 1 ? model.name : null, 'model', model.items.length > 1 ? item.item : null)}.fits`);
      }
    }
  };
  return (
    <span className="fx-bd-tools">
      {children}
      <button type="button" className="fx-bd-tool" aria-pressed={linked} title="One cursor on every map of the view" onClick={() => setLinked(!linked)}>
        Linked cursor
      </button>
      <DropMenu
        label="Display"
        at="end"
        target={<button type="button" className="fx-bd-tool">Display</button>}
        entries={[
          { section: 'Residuals' },
          { label: 'In σ', current: mode === 'sigma', onClick: () => setMode('sigma') },
          { label: 'Data − model', current: mode === 'difference', onClick: () => setMode('difference') },
          { section: 'Their rows' },
          { label: 'Shown', current: residuals, onClick: () => setResiduals(true) },
          { label: 'Hidden', current: !residuals, onClick: () => setResiduals(false) },
          { section: 'Colours' },
          { label: 'Shared', current: !own, onClick: () => setOwn(false) },
          { label: 'Each its own', current: own, onClick: () => setOwn(true) },
          { section: 'Size' },
          ...(['s', 'm', 'l'] as const).map((each) => ({ label: { s: 'Small', m: 'Medium', l: 'Large' }[each], current: size === each, onClick: () => setSize(each) })),
        ]}
      />
      <DropMenu
        label="Export"
        at="end"
        target={
          <button type="button" className="fx-bd-tool" disabled={models.length === 0}>
            Export
          </button>
        }
        entries={[
          { label: 'This view as PNG', onClick: () => void saving(picture('png')) },
          { label: 'This view as PDF', description: 'vector, for a paper', onClick: () => void saving(picture('pdf')) },
          { label: models.length > 1 ? 'The models as FITS' : 'The model as FITS', description: 'as the observation records it', onClick: () => void saving(saveModels) },
        ]}
      />
    </span>
  );
}

// The body of a board: the view chosen of its models (of a cube, one of
// CUBE_VIEWS; of others, theirs), what the library noted of them, and what
// failed to be saved; the data are those of the first model's evaluation
// (the same data for all)
export function BoardBody({
  models,
  data: dataName,
  display,
  view,
  onView,
  marks,
  onMarks,
}: {
  models: BoardModel[];
  // The name of the row of the data (e.g. 'Data', 'Dataset')
  data: string;
  display: BoardDisplay;
  view: CubeView;
  onView: (view: CubeView) => void;
  marks: Marks;
  onMarks: (change: (marks: Marks) => Marks) => void;
}) {
  const kind = kindOfModels(models);
  const switcher = kind === 'cube' ? <Segments label="The view" value={view} onChange={onView} items={CUBE_VIEWS} /> : <span className="fx-faint fx-small">{SHOWN[kind]}</span>;
  const props: ViewProps = {
    models,
    data: dataName,
    size: display.size,
    residuals: display.residuals,
    mode: display.mode,
    own: display.own,
    linked: display.linked,
    switcher,
    marks,
    onMarks,
  };
  const View = kind === 'cube' ? { channels: ChannelsView, pv: PVView, spectra: SpectraView, moments: MomentsView }[view] : { regions: RegionsView, slit: SlitView, maps: MapsView }[kind];
  // (a part alone has the notes of its model)
  const notes = [...new Set(models.flatMap((model) => (model.part ? [] : model.observed.notes)))];
  return (
    <div ref={display.view}>
      {display.failed && <p className="fx-bd-error">Not saved: {display.failed}</p>}
      <View {...props} />
      {notes.length > 0 && (
        <ul className="fx-notes fx-bd-notes">
          {notes.map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

// What chooses the part of a model shown alone (see useSetupObserved: the
// names of its parts, a component as 'galaxy.component' if several), or
// everything (null)
function PartMenu({ parts, part, onPart }: { parts: string[]; part: string | null; onPart: (part: string | null) => void }) {
  return (
    <DropMenu
      label="The part of the model"
      at="end"
      target={
        <button type="button" className="fx-bd-tool" aria-pressed={part !== null} title="The light of one part of the model alone, beside the data">
          Part: {part ?? 'everything'}
        </button>
      }
      entries={[
        { label: 'Everything', current: part === null, onClick: () => onPart(null) },
        { section: 'Alone, beside the data' },
        ...parts.map((name) => ({ label: name, current: part === name, onClick: () => onPart(name) })),
      ]}
    />
  );
}

// The colour of a part alone, apart from that of the model
const PART_COLOUR = 'var(--cat6)';

// What the boards of a fit show, the same at its starts and of each of its
// runs, which are compared by going from one to the other: the observation
// chosen, and the view, the part and the marks of each
interface Shown {
  chosen: number;
  views: Record<number, CubeView>;
  parts: Record<number, string | null>;
  marks: Record<number, Marks>;
}

const FitBoards = createContext<[Shown, Dispatch<SetStateAction<Shown>>] | null>(null);

export function FitBoardsProvider({ children }: { children: ReactNode }) {
  return <FitBoards.Provider value={useState<Shown>({ chosen: 0, views: {}, parts: {}, marks: {} })}>{children}</FitBoards.Provider>;
}

// The board of a fit: its one model through each of its observations, a
// tab each, and a part of it alone, if chosen
export function FitBoard({
  title,
  name,
  path,
  setup,
  observations,
  model,
  head,
}: {
  // What it shows ('At the starts', 'At the best fit'), and what the files
  // it saves are named after (e.g. the fit, or the fit and its run)
  title: string;
  name: string;
  // The setup: its file, and its options (null: as its file has them)
  path: string;
  setup: Options | null;
  // Its observations, in their order: the name of each (e.g. its piece;
  // none: as the library labels it), and its type (none: not known yet)
  observations: { name: string | null; type: string | null }[];
  // The name of the row of the model (e.g. 'Model', 'Best fit')
  model: string;
  // What goes after the merits in the head (e.g. those of the last run)
  head?: ReactNode;
}) {
  const display = useBoardDisplay();
  const boards = useContext(FitBoards);
  if (boards === null) throw new Error('the board of a fit is out of a FitBoardsProvider');
  const [{ chosen, views, parts, marks }, set] = boards;
  const count = Math.max(1, observations.length);
  const index = Math.min(chosen, count - 1);
  const observed = useSetupObserved(path, setup, index);
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  // (the observation as last observed stays while the setup changes, not
  // as another observation; the merits are of the whole setup)
  // (and while the setup has a mistake, its last picture, said to be one)
  const last = useLast(observed.data);
  const shown = last?.observation === index && (last.path === path || !observed.error) ? last : undefined;
  const merits = observed.data?.merits ?? null;
  const label = (i: number) => observations[i]?.name ?? merits?.observations[i]?.label ?? `observation ${i + 1}`;
  const type = (i: number) => (i === index && shown ? shown.type : (observations[i]?.type ?? null));
  const chi2 = (i: number) => merits?.observations[i]?.reduced_chi2 ?? null;
  // (the part chosen, while the model has it)
  const part = shown?.parts?.find((name) => name === parts[index]) ?? null;
  const alone = useSetupObserved(path, part === null ? undefined : setup, index, part);
  const models: BoardModel[] = shown ? [{ key: 'model', name: model, colour: null, chi2: chi2(index), observed: shown, items: itemArrays(shown) }] : [];
  if (shown && part !== null && alone.data?.observation === index && alone.data.part === part) {
    models.push({ key: 'part', name: part, colour: PART_COLOUR, chi2: null, observed: alone.data, items: itemArrays(alone.data), part: true });
  }
  const view = views[index] ?? 'channels';
  const missed = shown ? placementMiss(shown) : null;
  return (
    <section className="fx-card fx-board">
      <div className="fx-card-head fx-bd-head">
        <h2>{title}</h2>
        {merits?.reduced_chi2 != null && (
          <span className="fx-bd-merit">
            χ²ᵣ {significant(merits.reduced_chi2, 4)} <small>{count > 1 ? 'all observations' : ''}</small>
          </span>
        )}
        {merits && count > 1 && (
          <span className="fx-faint fx-small">
            {merits.observations
              .map((o, i) => (o.reduced_chi2 === null ? null : `${label(i)} ${significant(o.reduced_chi2, 4)}`))
              .filter(Boolean)
              .join(' · ')}
          </span>
        )}
        {head}
        {(observed.isFetching || alone.isFetching) && <span className="fx-faint fx-small fx-bd-busy">evaluating…</span>}
      </div>
      <div className="fx-bd-tabs" role="tablist" aria-label="The observations">
        {Array.from({ length: count }, (_, i) => (
          <button key={i} role="tab" className="fx-bd-tab" aria-selected={i === index} onClick={() => set((s) => ({ ...s, chosen: i }))}>
            {label(i)}
            <small>{[type(i) !== null ? kindOf(defs, type(i)!) : null, chi2(i) !== null ? `χ²ᵣ ${significant(chi2(i)!, 4)}` : null].filter(Boolean).join(' · ')}</small>
          </button>
        ))}
        <BoardTools display={display} models={models} name={[name, label(index)].join('-')} view={view}>
          {(shown?.parts?.length ?? 0) > 1 && <PartMenu parts={shown!.parts!} part={part} onPart={(next) => set((s) => ({ ...s, parts: { ...s.parts, [index]: next } }))} />}
        </BoardTools>
      </div>
      {missed && (
        <div className="fx-alert fx-bd-alert">
          <span className="fx-sign">!</span>
          <span>{missed}</span>
        </div>
      )}
      {part !== null && alone.error && <p className="fx-bd-error">Not shown alone: {alone.error.message}</p>}
      {observed.error && (
        <p className="fx-bd-error">
          {shown ? 'The last picture' : 'No board'}: {observed.error.message}
        </p>
      )}
      {models.length === 0 ? (
        !observed.error && (
          <div className="fx-bd-wait">
            <div className="gx-map-wait" />
          </div>
        )
      ) : (
        <BoardBody
          models={models}
          data="Data"
          display={display}
          view={view}
          onView={(next) => set((s) => ({ ...s, views: { ...s.views, [index]: next } }))}
          marks={marks[index] ?? NO_MARKS}
          onMarks={(change) => set((s) => ({ ...s, marks: { ...s.marks, [index]: change(s.marks[index] ?? NO_MARKS) } }))}
        />
      )}
    </section>
  );
}

// Why the model of an observation can be all but empty, if it is: the
// galaxy, at these values, outside its field or its channels (as the
// server places it; see the observation screen's placementChip)
function placementMiss(observed: SetupObserved): string | null {
  const { placement, velocities } = observed;
  if (placement?.in_field === false) return "At these values the galaxy's centre is outside the field: move it into the field.";
  if (placement?.in_channels === false && placement.velocity !== null && velocities?.length) {
    const range = `${significant(Math.min(...velocities), 4)} … ${significant(Math.max(...velocities), 4)} km/s`;
    return `At these values the galaxy's vsys, ${significant(placement.velocity, 4)} km/s, is outside the channels (${range}).`;
  }
  return null;
}

// The arrays of each data item of an observation observed, in the order of
// its models
export function itemArrays(observed: SetupObserved): ItemArrays[] {
  const of = (kind: string, item: string) => observed.arrays.find((array) => array.kind === kind && array.item === item);
  return observed.arrays
    .filter((array) => array.kind === 'model')
    .map((model) => ({
      item: model.item,
      model,
      data: of('data', model.item),
      error: of('error', model.item),
      residual: of('wresidual', model.item),
      difference: of('residual', model.item),
    }));
}

// The type of the options of an observation (none if not known)
export function observationType(options: Options | null | undefined): string | null {
  return typeof options?.type === 'string' ? options.type : null;
}

// What an observation is, in a few words, as the library titles its type
function kindOf(defs: Defs | undefined, type: string): string {
  return titled(defs, 'observation', type).label.toLowerCase();
}
