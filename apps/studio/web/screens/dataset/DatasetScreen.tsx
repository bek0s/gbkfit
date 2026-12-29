// The screens of a dataset: a new one, and one of the project (to look at,
// or to edit). Each is a view of its data (as large as the screen allows)
// and a sheet at its side: of a new one, its kind; its files; and, once
// it has data, what GBKFIT reads from their header, its spectral axis and
// the edits that prep makes (Prepare); and, of one of the project, how it
// was made and what uses it.
//
// A new dataset (or one edited) is added once it has no error; the
// counter in the head counts the errors and warnings and leads to the
// field of each (see ProblemsProvider). Without edits, the dataset
// reads its files as they are; with edits, of copies that prep writes into
// the project (the originals stay). Prepare can preview the copies first;
// adding keeps the preview, if it is of the edits as they are.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { kept } from '@/entities/dataset/arrays';
import {
  dataFiles,
  datasetOptions,
  draftOfDataset,
  draftOfPrepared,
  draftOfPreparation,
  hasEdits,
  KINDS,
  isReading,
  kindOfType,
  needsPrep,
  newDraft,
  NO_EDITS,
  NO_SPECTRAL,
  preparedOptions,
  prepRequest,
  savedAgain,
  suggestName,
  type Draft,
  type Edits,
  type Kind,
  type KindInfo,
  type Preparation,
  type PrepRequest,
  type Resolved,
} from '@/entities/dataset/dataset';
import { useDeleteDataFile } from '@/entities/dataset/files';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { useDefs } from '@/entities/library/queries';
import { typesOf } from '@/entities/library/schema';
import { useCreateBlock, usePiece } from '@/entities/piece/queries';
import { go, useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { BarTitle } from '@/features/blocks/BarTitle';
import { HeadMenu, useBlockHead } from '@/features/blocks/BlockMenu';
import { SaveButton, ScreenHead, UndoRedo } from '@/features/blocks/ScreenHead';
import { UsedBy } from '@/features/blocks/UsedBy';
import { useSaveBlock } from '@/features/drafts/useSaveBlock';
import type { SharedAnswer } from '@/features/drafts/questions';
import { UPDATE_FIRST, UpdateDialog, useOlder } from '@/features/projects/OlderProject';
import { call } from '@/shared/api/client';
import type { Piece, PreparedFiles } from '@/shared/api/contract';
import { useDescriptions, usePreparation } from '@/shared/api/queries';
import type { Problem } from '@/shared/lib/problems';
import { forgetUnsaved, useUnsaved } from '@/shared/lib/unsaved';
import { type Region } from '@/shared/map/pixels';
import { Button } from '@/shared/ui/button/Button';
import { Segments } from '@/shared/ui/field/Segments';
import { Select } from '@/shared/ui/field/Select';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { Picture } from '@/shared/ui/view/Picture';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { ToolText } from '@/shared/ui/view/ToolBar';
import { useCopyConfig } from './copyConfig';
import styles from './DatasetScreen.module.css';
import { Files } from './Files';
import { MadeFrom, originalsOf, preparedFilesOf } from './MadeFrom';
import { PrepareForm } from './Prepare';
import { DataProperties } from './Properties';
import { hasSpectralChoices, SpectralFields } from './Spectral';
import {
  dataKey,
  requestKey,
  useDatasetProblems,
  useDatasetTitle,
  useDraftState,
  useKeptOver,
  usePreparing,
  useResolved,
  type DraftState,
} from './useDatasetDraft';
import { DatasetViewer, type Selection } from './Viewer';

const hasErrors = (problems: readonly Problem[]) =>
  problems.some((problem) => problem.severity === 'error');

// A failure of the screen itself (e.g. writing the dataset), as a problem
// of no field
const failure = (message: string | null): Problem[] =>
  message ? [{ severity: 'error', path: [], message }] : [];

const NO_SELECTION: Selection = { region: null, band: null };

const NOTHING: Draft = { items: {}, spectral: NO_SPECTRAL, edits: NO_EDITS };

// ---------------------------------------------------------------------------
// A new dataset

export function NewDataset() {
  const project = useProjectPath();
  const taken = useProject(project).data?.names.datasets ?? [];
  const older = useOlder();
  const editor = useEditor(project, 'cube', newDraft('cube'));
  const create = useCreateBlock(project);
  // (the name follows the file of the data until the user types one)
  const [name, setName] = useState('');
  const [named, setNamed] = useState(false);
  const firstFile = editor.resolved.slots
    .map((slot) => editor.state.draft.items[slot.key].files.data?.file)
    .find((file) => file !== undefined);
  useEffect(() => {
    if (!named) setName(firstFile ? suggestName(firstFile, taken) : '');
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the names taken change as this one is added
  }, [firstFile, named]);
  const trimmed = name.trim();
  const commit = useCommit(project, editor, async (content) => {
    await create.mutateAsync({ folder: 'datasets', name: trimmed, content });
    forgetUnsaved();
    go({ kind: 'block', folder: 'datasets', name: trimmed });
  });
  const nameProblems: Problem[] =
    trimmed === ''
      ? [{ severity: 'error', path: ['name'], message: 'missing' }]
      : taken.includes(trimmed)
        ? [{ severity: 'error', path: ['name'], message: `'${trimmed}' taken` }]
        : [];
  const problems = [...editor.problems, ...nameProblems, ...failure(commit.error)];
  useUnsaved(firstFile !== undefined || named);
  const copying = useCopyConfig(editor.options);
  const leave = () => go({ kind: 'section', key: 'data' });
  if (older) return <UpdateDialog project={project} onClose={leave} />;
  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame className={styles.screen}>
        <ScreenHead
          menu={<HeadMenu label="The dataset" title="Copy its config" entries={copying.entries} />}
          title={
            <ProblemField path={['name']} label="Name" className={styles.nameField}>
              <input
                className={styles.name}
                value={name}
                placeholder="Name"
                aria-label="Name of the dataset"
                onChange={(event) => {
                  setName(event.target.value);
                  setNamed(true);
                }}
              />
            </ProblemField>
          }
        >
          <UndoRedo {...editor.state} />
          <Button kind="bare" title="Leaves without making it" onClick={leave}>
            Discard
          </Button>
          <SaveButton
            disabled={hasErrors(problems) || editor.reading}
            saving={commit.busy}
            title={commit.phase ?? undefined}
            onClick={commit.commit}
          />
        </ScreenHead>
        {copying.said}
        <EditorBody project={project} editor={editor} isNew />
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// What kind of data a new dataset is of: those of the library, in its
// order (those with no screen yet, apart); another starts its files anew
function KindRow({ kind, onChange }: { kind: Kind; onChange: (kind: Kind) => void }) {
  const types = typesOf(useDefs(), 'dataset').map((type) => ({
    ...type,
    kind: kindOfType(type.value),
  }));
  return (
    <div className={styles.kind}>
      <b>Kind</b>
      <Select
        label="The kind of data"
        value={kind}
        options={[
          ...types.flatMap(({ label, kind: each }) => (each ? [{ value: each, label }] : [])),
          { section: 'Not in Studio yet' },
          ...types.flatMap(({ label, value, kind: each }) =>
            each ? [] : [{ value: value as Kind, label, disabled: true }],
          ),
        ]}
        onChange={onChange}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// A dataset of the project

export function Dataset({ name }: { name: string }) {
  const project = useProjectPath();
  const piece = usePiece(project, 'datasets', name);
  const options = piece.data?.content;
  const kind = kindOfType(options?.type);
  const info = useKindInfo(kind);
  const title = useDatasetTitle(options?.type);
  const copying = useCopyConfig(options);
  const head = useBlockHead(project, 'datasets', name, { more: copying.entries });
  const older = useOlder();
  const draft = useMemo(
    () => (info && options ? draftOfDataset(info, options, project) : NOTHING),
    [info, options, project],
  );
  const resolved = useResolved(kind ?? 'cube', draft);
  const datasetProblems = useDatasetProblems(project, resolved, Boolean(info && options), true);
  const firstData =
    info && options ? Object.values(dataFiles(info, options, project))[0] : undefined;
  const preparation = usePreparation(firstData ?? null);
  const record = (preparation.data ?? null) as Preparation | null;
  const originals = record ? originalsOf(record) : [];
  const describeOriginals = useDescriptions(originals.map((path) => ({ path })));
  const [editing, setEditing] = useState<Draft | null>(null);
  const [selection, setSelection] = useState(NO_SELECTION);
  if (editing && info && piece.data) {
    return (
      <EditDataset
        name={name}
        info={info}
        saved={piece.data}
        record={record}
        initial={editing}
        onDone={() => setEditing(null)}
      />
    );
  }
  // (edited from the originals and the edits that made it, if its files
  // were prepared and the originals are there; or else from its files)
  const startEditing = () => {
    if (!info || !options) return;
    const canRedo =
      record !== null && originals.every((original) => !describeOriginals(original).error);
    setEditing(canRedo ? draftOfPreparation(info, options, record, project) : draft);
  };
  // (one that cannot be read, or shown, says so in place of the screen, as
  // every screen does)
  const unread =
    piece.error?.message ??
    (options && !kind ? `type '${String(options.type)}' has no screen` : null);
  return (
    <ProblemsProvider problems={datasetProblems}>
      <ScreenFrame className={styles.screen}>
        <ScreenHead title={head.title} menu={head.menu}>
          {info && (
            <Button
              disabled={older}
              title={older ? UPDATE_FIRST : 'Changes its files and how they are prepared'}
              onClick={startEditing}
            >
              Edit
            </Button>
          )}
        </ScreenHead>
        {copying.said}
        <ScreenState error={unread} />
        {info && options && (
          <SheetLayout
            picture={
              <Picture label="The data">
                <DatasetViewer
                  resolved={resolved}
                  dataset={
                    hasErrors(datasetProblems) || isReading(resolved) ? null : { project, options }
                  }
                  edits={null}
                  selection={selection}
                  onSelection={setSelection}
                />
              </Picture>
            }
            sheet={
              <Sheet label="The dataset">
                <Section id="ds-made" title="Made from">
                  {preparation.isLoading ? (
                    <Note>…</Note>
                  ) : (
                    <MadeFrom project={project} info={info} dataset={options} record={record} />
                  )}
                </Section>
                <Files project={project} resolved={resolved} />
                <Section id="ds-properties" title="Properties">
                  <DataProperties resolved={resolved} kindTitle={title} />
                </Section>
                {hasSpectralChoices(resolved) && (
                  <Section id="ds-spectral" title="Spectral axis">
                    <SpectralFields resolved={resolved} />
                  </Section>
                )}
                <UsedBy project={project} folder="datasets" name={name} />
              </Sheet>
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// A dataset of the project being edited: saved over it (with the options
// saved that its draft does not hold); the copies that prep made before
// and no longer used go
function EditDataset({
  name,
  info,
  saved,
  record,
  initial,
  onDone,
}: {
  name: string;
  info: KindInfo;
  saved: Piece;
  record: Preparation | null;
  initial: Draft;
  onDone: () => void;
}) {
  const project = useProjectPath();
  const editor = useEditor(project, info.kind, initial);
  // (edited since it opened: from the dataset as it was then)
  const saving = useSaveBlock(project, { folder: 'datasets', name }, saved, true);
  const remove = useDeleteDataFile();
  const client = useQueryClient();
  // (asked before its files are prepared)
  const to = useRef<SharedAnswer>('all');
  const commit = useCommit(project, editor, async (options, prepared) => {
    const content = savedAgain(info, saved.content, options, prepared);
    if (!(await saving.write({ content, values: null }, to.current))) return;
    // (the copies of the last preparation that the dataset no longer reads;
    // the server keeps any that the project still names)
    if (record) {
      const kept = new Set(
        Object.values(draftOfDataset(info, content, project).items).flatMap((item) =>
          Object.values(item.files).map((file) => file.file),
        ),
      );
      for (const file of preparedFilesOf(record))
        if (!kept.has(file)) await remove.mutateAsync(file).catch(() => undefined);
    }
    void client.invalidateQueries({ queryKey: ['preparation'] });
    onDone();
  });
  const save = async () => {
    const answer = await saving.ask();
    if (answer === null) return;
    to.current = answer;
    commit.commit();
  };
  const dirty = JSON.stringify(editor.state.draft) !== JSON.stringify(initial);
  useUnsaved(dirty);
  const copying = useCopyConfig(savedAgain(info, saved.content, editor.options, false));
  const problems = [...editor.problems, ...failure(commit.error)];
  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame className={styles.screen}>
        <ScreenHead
          title={<BarTitle>{name}</BarTitle>}
          dirty={dirty}
          menu={<HeadMenu label="The dataset" title="Copy its config" entries={copying.entries} />}
        >
          <UndoRedo {...editor.state} />
          <Button kind="bare" title="Leaves it as it was" onClick={onDone}>
            Cancel
          </Button>
          <SaveButton
            disabled={hasErrors(problems) || editor.reading || !dirty}
            saving={commit.busy}
            title={commit.phase ?? undefined}
            onClick={() => void save()}
          />
        </ScreenHead>
        {copying.said}
        <EditorBody project={project} editor={editor} />
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// ---------------------------------------------------------------------------
// The editor of a draft (of a new dataset, or of one edited)

type PreviewStatus = 'none' | 'running' | 'ready' | 'stale' | 'failed' | 'gone';

interface Editor {
  state: DraftState;
  resolved: Resolved;
  // The problems of the draft (see problemsOf), those of its preview with
  // them; whether it waits for a header; its options as a dataset
  problems: Problem[];
  reading: boolean;
  options: Record<string, unknown>;
  // What prepares the files of the draft (null: it needs nothing, or it
  // needs something first)
  request: PrepRequest | null;
  preview: ReturnType<typeof usePreparing>;
  previewStatus: PreviewStatus;
  // The files of the preview, resolved (null: none to look at)
  prepared: Resolved | null;
}

function useEditor(project: string, startKind: Kind, startDraft: Draft): Editor {
  const state = useDraftState(startKind, startDraft);
  const { kind } = state;
  const resolved = useResolved(kind, state.draft);
  useKeptOver(state, resolved);
  const own = useDatasetProblems(project, resolved, true, true);
  const reading = isReading(resolved);
  const request = !hasErrors(own) && !reading && needsPrep(resolved) ? prepRequest(resolved) : null;
  const preview = usePreparing(project, dataKey(state.draft.items));
  const done =
    preview.preparation?.state === 'complete' && preview.preparation.is_preview
      ? preview.preparation
      : null;
  const files = done?.files.length ? done.files : null;
  const prepared = useResolved(kind, files ? draftOfPrepared(resolved, files) : NOTHING);
  const previewStatus: PreviewStatus = preview.running
    ? 'running'
    : preview.error
      ? 'failed'
      : done && !files
        ? 'gone'
        : files
          ? request && preview.key === requestKey(request)
            ? 'ready'
            : 'stale'
          : 'none';
  const previewProblems: Problem[] =
    previewStatus === 'failed' && preview.error
      ? preview.error
          .split('\n')
          .filter((line) => line.trim())
          .map((message) => ({ severity: 'error', path: ['prepare'], message }))
      : [];
  const options = datasetOptions(resolved, project);
  return {
    state,
    resolved,
    problems: [...own, ...previewProblems],
    reading,
    options,
    request,
    preview,
    previewStatus,
    prepared: files ? prepared : null,
  };
}

// Adds (or saves) the dataset of an editor: of its files as they are, or
// of the copies of its preview (kept), or of copies that prep writes now
// (prepared)
function useCommit(
  project: string,
  editor: Editor,
  write: (content: Record<string, unknown>, prepared: boolean) => Promise<void>,
) {
  const keep = useMutation({
    mutationFn: (id: string) => call('post', '/preparations/{id}/keep', { path: { id } }),
  });
  const { prepare, preparation, ...preparing } = usePreparing(
    project,
    dataKey(editor.state.draft.items),
  );
  const [writing, setWriting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const finished = useRef<string | null>(null);
  const finish = async (prepared: readonly PreparedFiles[] | null) => {
    setWriting(true);
    setError(null);
    try {
      await write(
        prepared
          ? preparedOptions(editor.resolved, prepared, project)
          : datasetOptions(editor.resolved, project),
        prepared !== null,
      );
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setWriting(false);
    }
  };
  // (the files prepared, the dataset is written; once for each preparation)
  useEffect(() => {
    if (preparation?.state === 'complete' && finished.current !== preparation.id) {
      finished.current = preparation.id;
      void finish(preparation.files);
    }
  });
  const commit = () => {
    setError(null);
    if (editor.request === null) return void finish(null);
    const preview = editor.preview.preparation;
    if (editor.previewStatus === 'ready' && preview) {
      keep.mutate(preview.id, { onSuccess: ({ files }) => finish(files) });
      return;
    }
    prepare(editor.request, false);
  };
  const isPreparing = preparing.running || keep.isPending;
  return {
    commit,
    busy: isPreparing || writing,
    phase: isPreparing ? 'Preparing the files…' : writing ? 'Saving…' : null,
    error: error ?? preparing.error ?? keep.error?.message ?? null,
  };
}

function EditorBody({
  project,
  editor,
  isNew = false,
}: {
  project: string;
  editor: Editor;
  isNew?: boolean;
}) {
  const { state, resolved, prepared, previewStatus } = editor;
  const { kind, draft } = state;
  const title = useDatasetTitle(KINDS[kind].type);
  const [showing, setShowing] = useState<'original' | 'prepared'>('original');
  // (a selection of each view, of the data it was made on: their pixels
  // differ, e.g. cropped; the crop is set from that of the original)
  const files = dataKey(draft.items);
  const [made, setSelections] = useState({ files, original: NO_SELECTION, prepared: NO_SELECTION });
  const selections =
    made.files === files ? made : { files, original: NO_SELECTION, prepared: NO_SELECTION };
  const selection = selections.original;
  // (of maps, the one whose files were set last shows as they are read)
  const [lastSet, setLastSet] = useState<string>();
  // (a preview shows as it is ready)
  const previewId = editor.preview.preparation?.id;
  const hasPreview = prepared !== null;
  useEffect(() => {
    if (hasPreview) setShowing('prepared');
  }, [previewId, hasPreview]);
  const first = firstArray(resolved);
  const hasData = resolved.slots.some((slot) => draft.items[slot.key].files.data !== undefined);
  const view = showing === 'prepared' && prepared ? 'prepared' : 'original';
  const shown = view === 'prepared' && prepared ? prepared : resolved;
  const toggle = prepared && (
    <>
      <Segments
        options={[
          { value: 'original', label: 'Original' },
          { value: 'prepared', label: 'Prepared' },
        ]}
        value={showing}
        label="The files shown"
        onChange={setShowing}
      />
      {view === 'prepared' && previewStatus === 'stale' && <ToolText>Of earlier edits</ToolText>}
    </>
  );
  const isShownRead =
    view === 'prepared' ? !isReading(shown) : !editor.reading && !hasErrors(editor.problems);
  const datasetShown = isShownRead ? { project, options: datasetOptions(shown, project) } : null;
  const isEdited = hasEdits(
    draft.edits,
    resolved.slots.map((slot) => slot.key),
  );
  const cropTo = ([x0, x1, y0, y1]: Region) =>
    ({ x: [String(x0), String(x1)], y: [String(y0), String(y1)] }) satisfies Partial<Edits>;
  const cropToSelection =
    selection.region === null && selection.band === null
      ? undefined
      : () =>
          state.setEdits({
            ...draft.edits,
            ...(selection.region ? cropTo(selection.region) : {}),
            ...(selection.band && kind === 'cube'
              ? { channels: [String(selection.band[0]), String(selection.band[1])] }
              : {}),
          });
  return (
    <SheetLayout
      picture={
        <Picture label="The data">
          <DatasetViewer
            key={view}
            resolved={shown}
            dataset={datasetShown}
            edits={view === 'original' ? draft.edits : null}
            onCrop={
              view === 'original'
                ? (crop) => state.setEdits({ ...draft.edits, ...cropTo(crop) })
                : undefined
            }
            selection={selections[view]}
            onSelection={(next) => setSelections({ ...selections, [view]: next })}
            start={lastSet}
            tools={toggle}
          />
        </Picture>
      }
      sheet={
        <Sheet label="The dataset">
          {isNew && <KindRow kind={kind} onChange={state.setKind} />}
          <Files
            project={project}
            resolved={resolved}
            onItem={(key, item) => {
              setLastSet(key);
              state.setItem(key, item);
            }}
            onRemove={state.removeItem}
            onFootprint={state.setFootprint}
            onEdits={state.setEdits}
          />
          {hasData && (
            <Section id="ds-properties" title="Properties">
              <DataProperties resolved={resolved} kindTitle={isNew ? null : title} />
            </Section>
          )}
          {hasSpectralChoices(resolved) && (
            <Section id="ds-spectral" title="Spectral axis">
              <SpectralFields resolved={resolved} onChange={state.setSpectral} />
            </Section>
          )}
          {first && kept(first).length === KINDS[kind].ndim && (
            <Section
              id="ds-prepare"
              title="Prepare"
              actions={
                <Button
                  kind="small"
                  disabled={!isEdited}
                  title="Clears the edits"
                  onClick={() => state.setEdits(NO_EDITS)}
                >
                  Clear
                </Button>
              }
            >
              <ProblemField path={['prepare']} label="Prepare">
                <PrepareForm
                  resolved={resolved}
                  onEdits={state.setEdits}
                  onCropToSelection={cropToSelection}
                />
                {isEdited && <PreviewBar editor={editor} onShow={() => setShowing('prepared')} />}
              </ProblemField>
            </Section>
          )}
        </Sheet>
      }
    />
  );
}

// The foot of Prepare: what the edits do to the files, and their preview
function PreviewBar({
  editor: { request, previewStatus, preview },
  onShow,
}: {
  editor: Editor;
  onShow: () => void;
}) {
  const status: Record<PreviewStatus, string> = {
    none: '',
    running: 'Preparing…',
    ready: 'Preview of these edits',
    stale: 'Preview of earlier edits',
    failed: 'Preview failed',
    gone: 'Preview removed',
  };
  return (
    <div className={styles.preview}>
      <span>{status[previewStatus]}</span>
      {previewStatus === 'ready' ? (
        <Button title="Shows the prepared files" onClick={onShow}>
          Show
        </Button>
      ) : (
        <Button
          title="Makes the prepared files, to look at; Save keeps them"
          disabled={request === null || previewStatus === 'running'}
          onClick={() => request && preview.prepare(request, true)}
        >
          {previewStatus === 'stale' || previewStatus === 'gone' ? 'Preview again' : 'Preview'}
        </Button>
      )}
    </div>
  );
}

// The data of the first item of a draft, once described
function firstArray({ slots, arrays }: Resolved) {
  return slots.map((slot) => arrays[slot.key]?.found.data).find((data) => data !== undefined);
}
