// The files of a dataset, a section of its sheet: for each item (the cube,
// the flux map, or each moment map, a piece that folds), its data, its
// errors (a file, or one value) and its mask, a row each, and the
// footprint of the dataset. A row says what is read, a line a fact (see
// data-files/FileEditor): where it comes from, its array (of a file of
// several; and of an array of several images, which of them), and how it
// is read (the unit of the data, what the errors are, what the mask
// marks); its parts with problems are marked, and the field of the
// problems of the row says why.
// Editing, each fact is set where it is said: where it comes from by its
// menu (a file of the workspace or of this computer, each copied into the
// project; of a map, the file of another one; of a companion of the data,
// an array of the file of the data; of the errors, one value), its array
// by its menu, how it is read by a small control in the line.
import { useCallback, useState, type ReactNode } from 'react';
import { arrayLabel, imagesOf, sameImages } from '@/entities/dataset/arrays';
import {
  EMPTY_ITEM,
  ERROR_KINDS,
  errorKindOf,
  errorsMadeFrom,
  fileArray,
  isEmpty,
  MASK_KINDS,
  maskKindOf,
  NO_ARRAYS,
  presentSlots,
  slotName,
  withPlane,
  type Arrays,
  type Edits,
  type FileArray,
  type Item,
  type Resolved,
  type Role,
  type Slot,
} from '@/entities/dataset/dataset';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import {
  ArrayButton,
  arrayEntries,
  FileLine,
  FilePair,
  FileSummary,
  PlaneButton,
  SourceButton,
  sourceEntries,
} from '@/features/data-files/FileEditor';
import { useFileSource, type FileSource } from '@/features/data-files/FileSources';
import type { ArrayInfo } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { Button } from '@/shared/ui/button/Button';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { NumberField } from '@/shared/ui/field/NumberInput';
import { Segments } from '@/shared/ui/field/Segments';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { FoldScope } from '@/shared/ui/sheet/fold';
import { PieceHead, pieceColour } from '@/shared/ui/sheet/pieces';
import { Section } from '@/shared/ui/sheet/section';
import { ProblemField, useProblemsAt, useSeverityWithin } from '@/shared/ui/state/Problems';

type Path = (string | number)[];

// The ways to give a file (see Row)
type Sources = Pick<FileSource, 'fromWorkspace' | 'fromComputer'>;

// The data of an item, as its companions see them: their file, its
// arrays, and their own, with its plane (see FileArray)
interface OfData {
  file: string | undefined;
  arrays: ArrayInfo[];
  array: ArrayInfo | undefined;
  plane: number | undefined;
}

// The data of another map of the dataset: its name, and as OfData
type OtherMap = OfData & { name: string };

export function Files({
  project,
  resolved,
  onItem,
  onRemove,
  onFootprint,
  onEdits,
}: {
  project: string;
  resolved: Resolved;
  // How the items change (none: read only), and how a map goes
  onItem?: (key: string, item: Item) => void;
  onRemove?: (key: string) => void;
  onFootprint?: (file: FileArray | undefined) => void;
  // How the edits change: of the errors that prep makes
  onEdits?: (edits: Edits) => void;
}) {
  const { kind, draft, arrays } = resolved;
  const info = useKindInfo(kind);
  const made = errorsMadeFrom(resolved);
  const slots = info ? presentSlots(info, draft) : [];
  // (none has anything: the data of each are asked for)
  const needed = slots.every((slot) => isEmpty(draft.items[slot.key]));
  const footprint = <FootprintRow project={project} resolved={resolved} onFile={onFootprint} />;
  const rowsOf = (slot: Slot, others: OtherMap[] = []) => (
    <ItemRows
      slot={slot}
      others={others}
      project={project}
      resolved={resolved}
      onChange={onItem && ((item) => onItem(slot.key, item))}
      needed={needed}
      made={made}
      onMade={
        kind === 'cube' && onEdits
          ? (noise) => onEdits({ ...draft.edits, noise, added: '' })
          : undefined
      }
    />
  );
  if (kind !== 'moments') {
    return (
      <Section id="ds-files" title="Files">
        {slots.map((slot) => (
          <div key={slot.key}>{rowsOf(slot)}</div>
        ))}
        {footprint}
      </Section>
    );
  }
  const maps = slots.map((slot): OtherMap => ({
    name: slotName(slot),
    ...ofDataOf(draft.items[slot.key], arrays[slot.key]),
  }));
  const count = maps.filter((map) => map.file !== undefined).length;
  const absent = (info?.slots ?? []).filter((slot) => !slots.includes(slot));
  return (
    <Section
      id="ds-files"
      title="Files"
      note={count > 0 && `${count} ${count === 1 ? 'map' : 'maps'}`}
      actions={
        onItem &&
        absent.length > 0 && (
          <Menu
            label="Add map"
            side="end"
            entries={absent.map((slot) => ({
              label: slotName(slot),
              onClick: () => onItem(slot.key, EMPTY_ITEM),
            }))}
            target={<Button kind="small">+ Add map</Button>}
          />
        )
      }
    >
      <ProblemField path={['files']} label="Files" className="sh-pieces ds-maps">
        {slots.map((slot, i) => (
          <MapPiece
            key={slot.key}
            slot={slot}
            colour={pieceColour(i)}
            data={maps[i]}
            onRemove={onRemove && (() => onRemove(slot.key))}
          >
            {rowsOf(
              slot,
              maps.filter((map) => map !== maps[i] && map.file !== undefined),
            )}
          </MapPiece>
        ))}
      </ProblemField>
      {footprint}
    </Section>
  );
}

// A map of a dataset of maps: a piece that folds to a line, with the array
// or the file of its data; folded, it is marked by the worst of the
// problems of its rows, which open it as they are shown
function MapPiece({
  slot,
  colour,
  data,
  onRemove,
  children,
}: {
  slot: Slot;
  colour: string;
  data: OfData;
  onRemove?: () => void;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(true);
  const unfold = useCallback(() => setOpen(true), []);
  const id = `ds-map-${slot.key}`;
  const severity = useSeverityWithin(id);
  const name = slotName(slot);
  return (
    <div
      className="sh-piece"
      data-open={open || undefined}
      data-severity={(!open && severity) || undefined}
      style={{ ['--piece' as string]: `var(--${colour})` }}
    >
      <PieceHead
        kind="map"
        name={name}
        summary={data.array?.name || data.file?.split('/').pop() || '–'}
        open={open}
        onFold={() => setOpen(!open)}
        end={onRemove && <RemoveButton label={`Remove ${name.toLowerCase()}`} onClick={onRemove} />}
      />
      <div className="sh-piece-body" hidden={!open}>
        <FoldScope id={id} open={unfold}>
          {children}
        </FoldScope>
      </div>
    </div>
  );
}

// The data of an item (see OfData)
function ofDataOf(item: Item | undefined, of: Arrays = NO_ARRAYS): OfData {
  return {
    file: item?.files.data?.file,
    arrays: of.inFile.data ?? [],
    array: of.found.data,
    plane: item?.files.data?.plane,
  };
}

function ItemRows({
  slot,
  others,
  project,
  resolved,
  onChange,
  needed,
  made,
  onMade,
}: {
  slot: Slot;
  // The other maps of its dataset that have data
  others: OtherMap[];
  project: string;
  resolved: Resolved;
  onChange?: (item: Item) => void;
  // Whether its data are asked for
  needed: boolean;
  // What prep makes its errors from, if it does, and how to have it make
  // them from the noise, or not (none: of a cube alone)
  made: 'noise' | 'added' | null;
  onMade?: (fromNoise: boolean) => void;
}) {
  const itemKey = slot.key;
  // (a map is named, among those of a dataset of maps)
  const name = resolved.kind === 'moments' ? slotName(slot) : undefined;
  const item = resolved.draft.items[itemKey];
  const arrays = resolved.arrays[itemKey] ?? NO_ARRAYS;
  // (a file removed is no longer among the files, rather than one of none;
  // what was said of a file goes with it, and with its array; a file of
  // errors replaces their one value)
  const setFile = (role: Role, file: FileArray | undefined) => {
    const { [role]: _gone, ...others } = item.files;
    const reset =
      role === 'data'
        ? { unit: '' }
        : role === 'error'
          ? { errorKind: null, errorValue: null }
          : { maskKind: null };
    onChange?.({ ...item, files: file ? { ...others, [role]: file } : others, ...reset });
  };
  const setPlane = (role: Role, plane: number) => onChange?.(withPlane(item, arrays, role, plane));
  // (one value of errors replaces their file)
  const setErrorValue = (value: string) => {
    const { error: _gone, ...others } = item.files;
    onChange?.({ ...item, files: others, errorKind: null, errorValue: value });
  };
  const data = arrays.found.data;
  const ofData = ofDataOf(item, arrays);
  // (an array chosen for the data is on the image that the one before it
  // was on, or else on that of another map, e.g. of the same line)
  const setDataArray = (array: ArrayInfo) => {
    const like =
      [ofData, ...others].find((of) => of.plane !== undefined && sameImages(of.array, array)) ??
      ofData;
    setFile('data', fileArray(item.files.data!.file, ofData.arrays, array, like));
  };
  const errorKind = errorKindOf(item, arrays);
  const knownKind = ERROR_KINDS.find((k) => k.kind === errorKind);
  const maskKind = maskKindOf(item, arrays);
  return (
    <div className="ds-rows">
      <Row
        title="Data"
        of={name}
        path={[itemKey, 'data']}
        catches={[itemKey]}
        project={project}
        onFile={onChange && ((file) => setFile('data', { file }))}
        onRemove={onChange && item.files.data ? () => setFile('data', undefined) : undefined}
      >
        {(sources) => (
          <DataLines
            path={[itemKey, 'data']}
            unitPath={[itemKey, 'unit']}
            chosen={item.files.data}
            inFile={arrays.inFile.data}
            found={data}
            unit={item.unit}
            headerUnit={data?.unit ?? undefined}
            sources={sources}
            others={others}
            needed={needed}
            onFile={(file) => setFile('data', { file })}
            onArray={setDataArray}
            onPlane={(plane) => setPlane('data', plane)}
            onUnit={(unit) => onChange?.({ ...item, unit })}
          />
        )}
      </Row>
      <Row
        title="Errors"
        of={name}
        path={[itemKey, 'error']}
        catches={[itemKey, 'error_kind']}
        project={project}
        onFile={onChange && ((file) => setFile('error', { file }))}
        onRemove={
          made === 'noise' && onMade
            ? () => onMade(false)
            : onChange && (item.files.error || item.errorValue !== null)
              ? () => setFile('error', undefined)
              : undefined
        }
      >
        {(sources) => (
          <CompanionLines
            name="errors"
            path={[itemKey, 'error']}
            readingPath={[itemKey, 'error_kind']}
            chosen={item.files.error}
            value={item.errorValue}
            ofData={ofData}
            inFile={arrays.inFile.error}
            found={arrays.found.error}
            sources={sources}
            onFile={(file) => setFile('error', file)}
            onPlane={(plane) => setPlane('error', plane)}
            onValue={setErrorValue}
            made={made && MADE_FROM[made]}
            onNoise={
              onMade &&
              (() => {
                setFile('error', undefined);
                onMade(true);
              })
            }
            rms={data?.rms}
            valueHint={
              resolved.kind === 'cube' ? 'e.g. the rms of a radio cube' : 'The same for every pixel'
            }
            unit={unitText(data?.unit)}
            onUnit={() => onChange?.({ ...item, unit: data?.unit ?? '' })}
            fact={knownKind?.title}
            asked="σ, σ² or 1/σ²?"
            reading={
              <Segments
                size="small"
                options={ERROR_KINDS.map(({ kind, title, text }) => ({
                  value: kind,
                  label: title,
                  title: text,
                }))}
                value={errorKind}
                label="What the errors are"
                onChange={(kind) => onChange?.({ ...item, errorKind: kind })}
              />
            }
          />
        )}
      </Row>
      <Row
        title="Mask"
        of={name}
        path={[itemKey, 'mask']}
        project={project}
        onFile={onChange && ((file) => setFile('mask', { file }))}
        onRemove={onChange && item.files.mask ? () => setFile('mask', undefined) : undefined}
      >
        {(sources) => (
          <CompanionLines
            name="mask"
            path={[itemKey, 'mask']}
            readingPath={[itemKey, 'mask_kind']}
            chosen={item.files.mask}
            ofData={ofData}
            inFile={arrays.inFile.mask}
            found={arrays.found.mask}
            sources={sources}
            onFile={(file) => setFile('mask', file)}
            onPlane={(plane) => setPlane('mask', plane)}
            fact={MASK_KINDS.find((k) => k.kind === maskKind)?.fact}
            readingLabel="≠ 0"
            reading={
              <Segments
                size="small"
                options={MASK_KINDS.map(({ kind, text }) => ({
                  value: kind,
                  label: text.split(' ')[0].toLowerCase(),
                  title: text,
                }))}
                value={maskKind}
                label="What the mask marks where it is not 0"
                onChange={(kind) => onChange?.({ ...item, maskKind: kind })}
              />
            }
          />
        )}
      </Row>
    </div>
  );
}

// The footprint of a dataset (one for all its items: see the library's
// DatasetGrid), a companion of the data of the first item
function FootprintRow({
  project,
  resolved,
  onFile,
}: {
  project: string;
  resolved: Resolved;
  onFile?: (file: FileArray | undefined) => void;
}) {
  const { slots, draft, arrays, footprint } = resolved;
  const first = slots[0]?.key;
  const ofData = ofDataOf(draft.items[first], arrays[first]);
  return (
    <Row
      title="Footprint"
      path={['footprint']}
      project={project}
      onFile={onFile && ((file) => onFile({ file }))}
      onRemove={onFile && draft.footprint ? () => onFile(undefined) : undefined}
    >
      {(sources) => (
        <CompanionLines
          name="footprint"
          path={['footprint']}
          chosen={draft.footprint}
          ofData={ofData}
          inFile={draft.footprint && footprint.inFile}
          found={footprint.found}
          sources={sources}
          onFile={(file) => onFile?.(file)}
          onPlane={(plane) => draft.footprint && onFile?.({ ...draft.footprint, plane })}
        />
      )}
    </Row>
  );
}

// A row of the files: its label, the lines of what it reads, and, if
// something is given, editing, the way to remove it; the field of the
// problems of its path (see ui/state/Problems). A file chosen of the
// workspace or of this computer is given to it (onFile; none: read only),
// and the progress of its copy is said under it.
function Row({
  title,
  of,
  path,
  catches,
  project,
  onFile,
  onRemove,
  children,
}: {
  title: string;
  // The map it is of, of several: its problems name it
  of?: string;
  path: Path;
  catches?: Path;
  project: string;
  onFile?: (path: string) => void;
  onRemove?: () => void;
  // Its lines, given the ways to give a file (none: read only)
  children: (sources: Sources | null) => ReactNode;
}) {
  const source = useFileSource(
    project,
    (file) => onFile?.(file),
    `Choose ${title.toLowerCase()} file${of ? ` of ${of}` : ''}`,
  );
  return (
    <ProblemField
      path={path}
      catches={catches}
      label={of ? `${of} › ${title}` : title}
      className="ds-row"
    >
      <div className="ds-row-line">
        <span className="ds-row-label">{title}</span>
        <div className="file-lines">{children(onFile ? source : null)}</div>
        {onRemove && (
          <RemoveButton faint label={`Remove ${title.toLowerCase()}`} onClick={onRemove} />
        )}
      </div>
      {source.status}
      {source.hidden}
    </ProblemField>
  );
}

// The data of an item: their file (from the workspace or this computer, or
// that of another map, which may hold them all), its array of several, and their unit while it is needed (the library
// finds a problem of it, or one is given), the one of their header as the
// text of the empty field; read only, as text
function DataLines({
  path,
  unitPath,
  chosen,
  inFile,
  found,
  unit,
  headerUnit,
  sources,
  others,
  needed,
  onFile,
  onArray,
  onPlane,
  onUnit,
}: {
  path: Path;
  unitPath: Path;
  chosen: FileArray | undefined;
  inFile: ArrayInfo[] | undefined;
  found: ArrayInfo | undefined;
  unit: string;
  headerUnit: string | undefined;
  sources: Sources | null;
  others: OtherMap[];
  needed: boolean;
  onFile: (file: string) => void;
  onArray: (array: ArrayInfo) => void;
  onPlane: (plane: number) => void;
  onUnit: (unit: string) => void;
}) {
  const ofFile = useProblemsAt(path, true);
  const ofPlane = useProblemsAt([...path, 'plane']);
  const ofUnit = useProblemsAt(unitPath);
  if (sources === null) {
    return chosen ? (
      <RowSummary
        path={path}
        chosen={chosen}
        inFile={inFile}
        found={found}
        fact={unit || undefined}
        factPath={unitPath}
        headerFact={headerUnit}
        asked="unit?"
      />
    ) : (
      <span className="file-none">–</span>
    );
  }
  const several = inFile !== undefined && inFile.length > 1;
  const images = imagesOf(found).length > 0;
  const files = [...new Set(others.map(({ file }) => file!))].filter(
    (file) => file !== chosen?.file,
  );
  const entries: MenuEntry[] = [
    ...files.map((file) => ({
      label: file.split('/').pop()!,
      description: `The file of ${others
        .filter((other) => other.file === file)
        .map(({ name }) => name.toLowerCase())
        .join(', ')}`,
      onClick: () => onFile(file),
    })),
    ...sourceEntries(sources),
  ];
  return (
    <>
      <FileLine>
        <SourceButton
          file={chosen?.file}
          label="Where the data come from"
          entries={entries}
          marked={needed ? 'error' : several ? null : ofFile}
        />
      </FileLine>
      {chosen && (several || images) && (
        <FileLine>
          {several && (
            <ArrayButton
              arrays={inFile}
              current={found}
              label="The array of the data"
              marked={ofFile ?? (images ? null : ofPlane)}
              onChoose={onArray}
            />
          )}
          <PlaneButton
            array={found}
            plane={chosen.plane}
            label="The plane of the data"
            marked={ofPlane}
            onChoose={onPlane}
          />
        </FileLine>
      )}
      {chosen && (unit !== '' || ofUnit !== null) && (
        <FileLine>
          <FilePair label="unit" wide marked={ofUnit}>
            <input
              className="file-field"
              value={unit}
              placeholder={headerUnit ?? 'FITS unit'}
              aria-label="The unit of the values"
              onChange={(event) => onUnit(event.target.value)}
            />
          </FilePair>
        </FileLine>
      )}
    </>
  );
}

// What prep makes the errors of a dataset from (see errorsMadeFrom)
const MADE_FROM = { noise: 'From the noise of each channel', added: 'The noise added' };

// A companion of the data (their errors, their mask, or the footprint):
// where it comes from (a file of the workspace or of this computer, an
// array of the file of the data, or, of errors, one value), its array (of
// a file of several), and how it is read (e.g. what the errors are); read
// only, as text. What is given, and how it is read, are marked by the
// problems of the row at their paths; one value is typed in its line.
function CompanionLines({
  name,
  path,
  readingPath,
  chosen,
  value,
  ofData,
  inFile,
  found,
  sources,
  onFile,
  onPlane,
  onValue,
  made,
  onNoise,
  rms,
  valueHint,
  unit,
  onUnit,
  fact,
  asked,
  readingLabel,
  reading,
}: {
  // What it is to the data (e.g. 'errors'), in the labels of its menus
  name: string;
  path: Path;
  readingPath?: Path;
  chosen: FileArray | undefined;
  // One value given, of errors (null: none; undefined: none can be)
  value?: string | null;
  ofData: OfData;
  inFile: ArrayInfo[] | undefined;
  found: ArrayInfo | undefined;
  sources: Sources | null;
  onFile: (file: FileArray) => void;
  onPlane: (plane: number) => void;
  onValue?: (value: string) => void;
  // What prep makes the errors from, as text, if it does, and the way to
  // have it make them from the noise (of a cube)
  made?: string | null;
  onNoise?: () => void;
  // What the header of the data says of their noise, or what one value is
  // where it says nothing, and their unit (of one value of errors)
  rms?: number | null;
  valueHint?: string;
  unit?: string | null;
  // Read them in the unit of the data, whatever their header says
  onUnit?: () => void;
  // How it is read, as text, and as asked while not said and needed
  fact?: string;
  asked?: string;
  // The control of how it is read, and its label
  readingLabel?: string;
  reading?: ReactNode;
}) {
  const ofFile = useProblemsAt(path, true);
  const ofPlane = useProblemsAt([...path, 'plane']);
  const ofReading = useProblemsAt(readingPath ?? null);
  if (sources === null) {
    if (value != null) return <ValueSummary path={path} value={value} unit={unit} />;
    return chosen ? (
      <RowSummary
        path={path}
        chosen={chosen}
        inFile={inFile}
        found={found}
        fact={fact}
        factPath={readingPath}
        asked={asked}
      />
    ) : (
      <span className="file-none">–</span>
    );
  }
  const taken = ofData.array && { array: ofData.array, by: 'the data' };
  const fromData = ofData.file !== undefined && ofData.arrays.length > 1;
  // (the ways of few first, the arrays of the file of the data, of many,
  // last)
  const entries: MenuEntry[] = [
    ...(onNoise
      ? [
          {
            label: MADE_FROM.noise,
            description: 'Made by Prepare',
            current: made === MADE_FROM.noise,
            onClick: onNoise,
          },
        ]
      : []),
    ...sourceEntries(sources),
    ...(onValue
      ? [
          {
            label: 'One value…',
            description: rms != null ? `The header says ${significant(rms, 3)}` : valueHint,
            current: value != null,
            onClick: () => onValue(value ?? (rms != null ? String(rms) : '')),
          },
        ]
      : []),
    ...(fromData
      ? [
          { section: 'Arrays of the data file' },
          ...arrayEntries(
            ofData.arrays,
            chosen?.file === ofData.file ? found : undefined,
            (array) => onFile(fileArray(ofData.file!, ofData.arrays, array, ofData)),
            taken,
          ),
        ]
      : []),
  ];
  const label = `Where the ${name} come${name === 'errors' ? '' : 's'} from`;
  if (value != null && onValue) {
    return (
      <>
        <FileLine>
          <SourceButton text="One value" label={label} entries={entries} />
        </FileLine>
        <FileLine>
          <FilePair marked={ofFile}>
            <NumberField
              className="file-field file-value"
              value={value}
              valid={(each) => each >= 0}
              allowed="0 or more"
              label={`The ${name} of every value`}
              onChange={onValue}
            />
            {unit && <span className="file-text">{unit}</span>}
          </FilePair>
        </FileLine>
      </>
    );
  }
  if (!chosen) {
    return (
      <FileLine>
        <SourceButton text={made ?? undefined} label={label} entries={entries} marked={ofFile} />
      </FileLine>
    );
  }
  const several = inFile !== undefined && inFile.length > 1;
  const isUnitUnread = found?.problems.some(
    ({ severity, path }) => severity === 'error' && path[0] === 'unit',
  );
  return (
    <>
      <FileLine>
        <SourceButton
          file={chosen.file}
          label={label}
          entries={entries}
          marked={several ? null : ofFile}
        />
      </FileLine>
      {(several || reading || imagesOf(found).length > 0) && (
        <FileLine>
          {several && (
            <ArrayButton
              arrays={inFile}
              current={found}
              label={`The array of the ${name}`}
              taken={chosen.file === ofData.file ? taken : undefined}
              marked={ofFile}
              onChoose={(array) => onFile(fileArray(chosen.file, inFile, array, ofData))}
            />
          )}
          <PlaneButton
            array={found}
            plane={chosen.plane}
            label={`The plane of the ${name}`}
            marked={ofPlane}
            onChoose={onPlane}
          />
          {reading && (
            <FilePair label={readingLabel} marked={ofReading}>
              {reading}
            </FilePair>
          )}
          {unit && found?.unit === null && (
            <span
              className="file-text"
              title={`Its header has no unit: read in that of the data, ${unit}`}
            >
              no unit
            </span>
          )}
        </FileLine>
      )}
      {unit && onUnit && isUnitUnread && (
        <FileLine>
          <FilePair label="unit" marked="error">
            <span className="file-text file-unread">{found?.unit}</span>
            <Button
              kind="link"
              onClick={onUnit}
              title={`Read them in the unit of the data, ${unit}, as their kind has it, whatever their header says`}
            >
              read as the data, {unit}
            </Button>
          </FilePair>
        </FileLine>
      )}
    </>
  );
}

// What a row of a file reads: its file, its array, if it is one of
// several (and its plane, of an array of several images), and how it is
// read; the file (its array, if shown) marked by the problems of the row's
// own path (e.g. of the wrong shape), how it is read by those of its
// option (factPath, e.g. [key, 'unit']). While that option has a problem
// and nothing is said of it, what the header says is shown in its place
// (e.g. a unit that is not one), or else it is asked for (e.g. 'unit?')
function RowSummary({
  path,
  chosen,
  inFile,
  found,
  fact,
  factPath,
  headerFact,
  asked,
}: {
  path: Path;
  chosen: FileArray;
  inFile: ArrayInfo[] | undefined;
  found: ArrayInfo | undefined;
  fact?: string;
  factPath?: Path;
  headerFact?: string;
  asked?: string;
}) {
  const ofFile = useProblemsAt(path, true);
  const ofReading = useProblemsAt(factPath ?? null);
  const several = inFile !== undefined && inFile.length > 1;
  const plane = chosen.plane === undefined ? undefined : imagesOf(found)[chosen.plane];
  const array =
    [several && found && arrayLabel(found), plane].filter(Boolean).join(' · ') || undefined;
  return (
    <FileSummary
      path={chosen.file}
      array={array}
      fact={fact ?? (ofReading ? (headerFact ?? asked) : undefined)}
      marks={{ name: array === undefined ? ofFile : null, array: ofFile, fact: ofReading }}
    />
  );
}

// One error for every value: the value (marked by the problems of the
// row), and under it its unit
function ValueSummary({
  path,
  value,
  unit,
}: {
  path: Path;
  value: string;
  unit: string | null | undefined;
}) {
  const severity = useProblemsAt(path, true);
  return (
    <span className="file-sum" data-name={severity ?? undefined}>
      <span className="file-sum-name">{value || '–'}</span>
      {unit && (
        <span className="file-sum-more">
          <span className="file-sum-fact">{unit}</span>
        </span>
      )}
    </span>
  );
}
