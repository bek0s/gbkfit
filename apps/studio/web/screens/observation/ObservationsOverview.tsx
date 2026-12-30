// The observations of the project at a glance, the screen of the section
// before any of its pieces is opened: a tab for each kind of piece of the
// section (its observations, and the PSFs, LSFs and noise they can share
// by name), each with how many there are, and a table of the pieces of the
// tab shown (see PieceRow), which the page remembers. An observation has
// its kind, its pixels and channels (its own: the data a setup pairs it
// with have theirs), and its PSF, LSF and noise in a few words, each with a
// link to its piece if it is shared; a shared part has its kind and its
// size (the FWHM of a PSF or an LSF as the server draws it, the level of a
// noise). A sign after a name says the worst of its problems, as the
// library finds them (of an observation, alone), all of them on hover. A
// click on the head of a column sorts by it, as the page remembers.
import { useMemo, type ReactNode, type Ref } from 'react';
import { useDefs } from '@/entities/library/queries';
import { titleOf, type Defs } from '@/entities/library/schema';
import { noiseOf } from '@/entities/observation/noiseText';
import { useNoiseDescription, useObservationDescription } from '@/entities/observation/queries';
import { usePiece } from '@/entities/piece/queries';
import type { ScreenFolder } from '@/entities/project/pieceKinds';
import { overviewOf } from '@/entities/location/navigation';
import { go, usePageLocation, useProjectPath } from '@/entities/location/pageLocation';
import { useProject } from '@/entities/project/queries';
import { useLsfDescription, usePsfDescription } from '@/entities/response/queries';
import {
  PieceLink,
  PieceRow,
  PieceTable,
  NoValue,
  rowProblems,
  TimeCell,
  timeOf,
  useReportRow,
  useRowDescribed,
  type TableColumn,
  type RowValues,
  type TableRow,
} from '@/features/pieces/PieceTable';
import { FROM_DATA } from '@/features/options/option';
import type { LsfDescription, PsfDescription } from '@/shared/api/contract';
import { isObject, objectAt, pairOf, type Options } from '@/shared/lib/options';
import type { Problem } from '@/shared/lib/problems';
import { inSentence, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { widthsText } from '@/shared/lib/widthText';
import { NumberCell } from '@/shared/ui/table/Table';
import { Faint } from '@/shared/ui/text/Faint';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import { Tabs } from '@/shared/ui/view/Tabs';
import { ViewBar } from '@/shared/ui/view/ViewTabs';
import styles from './ObservationsOverview.module.css';

// The folders of the section, a tab each
type Folder = 'observations' | 'psfs' | 'lsfs' | 'noise';

const TABS: { key: Folder; title: string; tip?: string }[] = [
  { key: 'observations', title: 'Observations' },
  { key: 'psfs', title: 'PSFs' },
  { key: 'lsfs', title: 'LSFs' },
  { key: 'noise', title: 'Noise', tip: 'Added to mock data' },
];

const OBSERVATION_COLUMNS: TableColumn[] = [
  { key: 'name', title: 'Observation', by: 'name' },
  { key: 'kind', title: 'Kind', by: 'kind' },
  { key: 'pixels', title: 'Pixels', by: 'the number of pixels', numeric: true },
  { key: 'channels', title: 'Channels', by: 'the number of channels', numeric: true },
  { key: 'psf', title: 'PSF', by: 'the FWHM of the PSF', isDescribed: true },
  { key: 'lsf', title: 'LSF', by: 'the FWHM of the LSF', isDescribed: true },
  { key: 'noise', title: 'Noise', by: 'the noise added to mock data' },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

// The columns of the shared parts of each kind: their size is the FWHM of
// a PSF or an LSF, the level of a noise
const PART_COLUMNS: Record<Exclude<Folder, 'observations'>, TableColumn[]> = {
  psfs: partColumns('PSF', { title: 'Size', by: 'the FWHM of the PSF', isDescribed: true }),
  lsfs: partColumns('LSF', { title: 'Width', by: 'the FWHM of the LSF', isDescribed: true }),
  noise: partColumns('Noise', { title: 'Level', by: 'the level of the noise' }),
};

function partColumns(title: string, size: Omit<TableColumn, 'key'>): TableColumn[] {
  return [
    { key: 'name', title, by: 'name' },
    { key: 'kind', title: 'Kind', by: 'kind' },
    { key: 'size', numeric: true, ...size },
    { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
  ];
}

export function ObservationsOverview() {
  const project = useProjectPath();
  const { screen } = usePageLocation();
  const info = useProject(project).data;
  const pieces = info?.names ?? {};
  const defs = useDefs();
  const tab =
    TABS.find((each) => screen.kind === 'section' && each.key === screen.folder) ?? TABS[0];
  const folder = tab.key;
  const names = pieces[folder] ?? [];
  const modifiedOf = (name: string) => info?.pieceOf(folder, name)?.modified ?? null;
  return (
    <ScreenFrame>
      <ViewBar>
        <Tabs
          label="The blocks of the section"
          items={TABS.map(({ key, title, tip }) => ({
            value: key,
            label: title,
            title: tip,
            count: (pieces[key] ?? []).length,
          }))}
          value={folder}
          onChange={(next) => go(overviewOf(next))}
        />
      </ViewBar>
      {folder === 'observations' ? (
        <PieceTable
          id="observations"
          columns={OBSERVATION_COLUMNS}
          names={names}
          none="No observations yet"
        >
          {(row) => (
            <ObservationRow
              project={project}
              pieces={pieces}
              defs={defs}
              modified={modifiedOf(row.name)}
              {...row}
            />
          )}
        </PieceTable>
      ) : (
        // (one table of each kind: its order and its rows its own)
        <PieceTable
          key={folder}
          id={folder}
          columns={PART_COLUMNS[folder]}
          names={names}
          none={`No ${inSentence(tab.title)} yet`}
        >
          {(row) => {
            const Row = PART_ROWS[folder];
            return <Row project={project} defs={defs} modified={modifiedOf(row.name)} {...row} />;
          }}
        </PieceTable>
      )}
    </ScreenFrame>
  );
}

// ---------------------------------------------------------------------------
// The observations

function ObservationRow({
  project,
  name,
  pieces,
  defs,
  modified,
  focus,
  isSortedByDescribed,
  onValues,
}: {
  project: string;
  // The pieces of the project, by folder
  pieces: Record<string, string[]>;
  defs: Defs | undefined;
  // When its file last changed (ISO 8601; null: not known)
  modified: string | null;
} & TableRow) {
  const piece = usePiece(project, 'observations', name);
  const options = piece.data?.content;
  const title = (family: string, type: unknown) => titleOf(defs, family, String(type));
  // (the piece of the project that a part names; null: none, or given in
  // place)
  const named = (folder: string, value: unknown) =>
    typeof value === 'string' && (pieces[folder] ?? []).includes(value) ? value : null;

  // (its PSF, LSF and noise: of the project, or given in place)
  const instrument = options ? objectAt(options, 'instrument') : {};
  const psfPiece = usePiece(project, 'psfs', named('psfs', instrument.psf)).data?.content;
  const lsfPiece = usePiece(project, 'lsfs', named('lsfs', instrument.lsf)).data?.content;
  const noisePiece = usePiece(project, 'noise', named('noise', options?.noise)).data?.content;
  const psfOptions = isObject(instrument.psf) ? instrument.psf : psfPiece;
  const lsfOptions = isObject(instrument.lsf) ? instrument.lsf : lsfPiece;
  const noiseOptions = isObject(options?.noise) ? options.noise : noisePiece;
  const { ref, isDescribed } = useRowDescribed({ isSortedByDescribed });
  const described = useObservationDescription(
    options && isDescribed ? { project, content: options } : null,
  );
  const psf = psfSize(described.data?.psf);
  const lsf = lsfSize(described.data?.lsf);

  const none = <NoValue reading={piece.isPending} />;
  const kindTitle = options ? title('observation', options.type) : null;
  // (its own; null: it gives none)
  const pixels = options?.size == null ? null : pairOf(options.size);
  const pixelCount = pixels && pixels[0] * pixels[1];
  const channelCount = objectAt(options ?? {}, 'spectral').size;
  const channels = typeof channelCount === 'number' ? channelCount : null;
  const psfText = partText(
    instrument.psf,
    psfOptions,
    psf,
    (type) => title('psf', type),
    named('psfs', instrument.psf) !== null,
  );
  const lsfText = partText(
    instrument.lsf,
    lsfOptions,
    lsf,
    (type) => title('lsf', type),
    named('lsfs', instrument.lsf) !== null,
  );
  const noiseText = noiseOptions ? noiseOf(noiseOptions, title) : null;
  const problems = rowProblems(piece, described);
  // (a size that it has not: that of the data of a fit, or none)
  const unsized = (key: string) =>
    described.data?.from_data.includes(key) ? <Faint>{FROM_DATA}</Faint> : none;

  // (what the row sorts by)
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({
      name,
      kind: kindTitle,
      pixels: pixelCount,
      channels,
      psf: psf.value,
      lsf: lsf.value,
      noise: noiseText,
      modified: time,
    }),
    [name, kindTitle, pixelCount, channels, psf.value, lsf.value, noiseText, time],
  );
  useReportRow(name, row, onValues);
  return (
    <PieceRow
      ref={ref}
      project={project}
      folder="observations"
      name={name}
      focus={focus}
      problems={problems}
    >
      <td>{kindTitle ?? none}</td>
      <NumberCell>{pixels?.join(' × ') ?? unsized('size')}</NumberCell>
      <NumberCell>{channels ?? unsized('spectral')}</NumberCell>
      <PartCell
        folder="psfs"
        value={instrument.psf}
        exists={named('psfs', instrument.psf) !== null}
        text={psfText ?? none}
        tip={psf.error}
      />
      <PartCell
        folder="lsfs"
        value={instrument.lsf}
        exists={named('lsfs', instrument.lsf) !== null}
        text={lsfText ?? none}
        tip={lsf.error}
      />
      <PartCell
        folder="noise"
        value={options?.noise}
        exists={named('noise', options?.noise) !== null}
        text={noiseText ?? none}
      />
      <TimeCell time={modified} />
    </PieceRow>
  );
}

// A PSF, LSF or noise of an observation: what it is in a few words, and,
// if it is shared, a link to its piece
// (of one it names that the project does not have, the name alone)
function PartCell({
  folder,
  value,
  exists,
  text,
  tip,
}: {
  folder: ScreenFolder;
  value: unknown;
  exists: boolean;
  text: ReactNode;
  tip?: string | null;
}) {
  return (
    <td title={tip ?? undefined}>
      <span className={styles.part}>
        {(typeof value !== 'string' || exists) && text}
        {typeof value === 'string' && <PieceLink folder={folder} name={value} exists={exists} />}
      </span>
    </td>
  );
}

// A PSF or an LSF of an observation in a few words, its kind and its size
// (e.g. 'Gaussian 3.53″'), of its options (of the project, if it has the
// piece it names, or in place); '…' while they are read, none if it has
// none or they cannot be
function partText(
  value: unknown,
  options: Options | undefined,
  size: Size,
  titleOf: (type: unknown) => string,
  exists: boolean,
): ReactNode | null {
  if (value == null || (typeof value === 'string' && !exists)) return null;
  if (options === undefined) return <NoValue reading />;
  return `${titleOf(options.type)}${size.text ? ` ${size.text}` : ''}`;
}

// ---------------------------------------------------------------------------
// The shared parts: PSFs, LSFs and noise

interface PartRowProps extends TableRow {
  project: string;
  defs: Defs | undefined;
  // When its file last changed (ISO 8601; null: not known)
  modified: string | null;
}

function PsfRow(props: PartRowProps) {
  const piece = usePiece(props.project, 'psfs', props.name);
  const options = piece.data?.content;
  const { ref, isDescribed } = useRowDescribed(props);
  const described = usePsfDescription(
    options && isDescribed ? { project: props.project, content: options } : null,
  );
  return (
    <PartRow
      {...props}
      ref={ref}
      folder="psfs"
      family="psf"
      piece={piece}
      described={described}
      size={psfSize(described.data)}
    />
  );
}

// (its width as its options give it: at no rest, which one of wavelength or
// frequency needs)
function LsfRow(props: PartRowProps) {
  const piece = usePiece(props.project, 'lsfs', props.name);
  const options = piece.data?.content;
  const { ref, isDescribed } = useRowDescribed(props);
  const described = useLsfDescription(
    options && isDescribed ? { project: props.project, content: options } : null,
  );
  return (
    <PartRow
      {...props}
      ref={ref}
      folder="lsfs"
      family="lsf"
      piece={piece}
      described={described}
      size={lsfSize(described.data)}
    />
  );
}

function NoiseRow(props: PartRowProps) {
  const piece = usePiece(props.project, 'noise', props.name);
  const options = piece.data?.content;
  const { ref, isDescribed } = useRowDescribed(props);
  const described = useNoiseDescription(
    options && isDescribed ? { project: props.project, content: options } : null,
  );
  return (
    <PartRow
      {...props}
      ref={ref}
      folder="noise"
      family="noise"
      piece={piece}
      described={described}
      size={noiseLevel(options)}
    />
  );
}

const PART_ROWS = { psfs: PsfRow, lsfs: LsfRow, noise: NoiseRow };

function PartRow({
  project,
  folder,
  family,
  name,
  defs,
  modified,
  focus,
  onValues,
  ref,
  piece,
  described,
  size,
}: {
  ref: Ref<HTMLTableRowElement>;
  folder: Exclude<Folder, 'observations'>;
  family: 'psf' | 'lsf' | 'noise';
  piece: ReturnType<typeof usePiece>;
  described: { problems: Problem[] };
  size: Size;
} & PartRowProps) {
  const options = piece.data?.content;
  const none = <NoValue reading={piece.isPending} />;
  const kindTitle =
    options && typeof options.type === 'string' ? titleOf(defs, family, options.type) : null;
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({ name, kind: kindTitle, size: size.value, modified: time }),
    [name, kindTitle, size.value, time],
  );
  useReportRow(name, row, onValues);
  return (
    <PieceRow
      ref={ref}
      project={project}
      folder={folder}
      name={name}
      focus={focus}
      problems={rowProblems(piece, described)}
    >
      <td>{kindTitle ?? none}</td>
      <NumberCell title={size.error ?? undefined}>{size.text ?? none}</NumberCell>
      <TimeCell time={modified} />
    </PieceRow>
  );
}

// ---------------------------------------------------------------------------
// Sizes

// The size of a PSF, an LSF or a noise in a few words, its value (what its
// column sorts by), and why it cannot be known (all null: not known yet,
// or none)
interface Size {
  text: string | null;
  value: number | null;
  error: string | null;
}

const NO_SIZE: Size = { text: null, value: null, error: null };

// The FWHM of a PSF (arcsec: one number if it is round, else those of its
// axes; it sorts by the FWHM of its area)
function psfSize(psf: PsfDescription | null | undefined): Size {
  if (!psf?.width) return { ...NO_SIZE, error: psf?.width_problem ?? null };
  const { fwhm_major: major, fwhm_minor: minor } = psf.width;
  return { text: widthsText(major, minor), value: Math.sqrt(major * minor), error: null };
}

function lsfSize(lsf: LsfDescription | null | undefined): Size {
  if (!lsf?.fwhm) return { ...NO_SIZE, error: lsf?.fwhm_problem ?? null };
  const { value, unit } = lsf.fwhm;
  return { text: `${significant(value, 3)} ${unitText(unit)}`, value, error: null };
}

// The level of a noise of its options: the dispersion it is of, or that it
// is of an error map
function noiseLevel(options: Options | undefined): Size {
  if (typeof options?.rms === 'number')
    return { text: significant(options.rms, 3), value: options.rms, error: null };
  if (options?.error != null) return { text: 'error map', value: null, error: null };
  return NO_SIZE;
}
