// The observations of the project at a glance, the screen of the section
// before any of its blocks is opened: a tab for each kind of block of the
// section (its observations, and the PSFs, LSFs and noise they can share
// by name), each with how many there are, and a table of the blocks of the
// tab shown (see BlockRow), which the page remembers. An observation has
// its kind, its pixels and channels (its own: the data a setup pairs it
// with have theirs), and its PSF, LSF and noise in a few words, each with a
// link to its block if it is shared; a shared part has its kind and its
// size (the FWHM of a PSF or an LSF as the server draws it, the level of a
// noise). A sign after a name says the worst of its problems, as the
// library finds them (of an observation, alone), all of them on hover. A
// click on the head of a column sorts by it, as the page remembers.
import { useMemo, type ReactNode } from 'react';
import { useDefs } from '@/entities/library/queries';
import { isObject, titleOf, type Defs, type Options } from '@/entities/library/schema';
import { noiseOf, objectAt, pairOf, textAt } from '@/entities/observation/observationOptions';
import { usePiece } from '@/entities/piece/queries';
import type { BlockFolder } from '@/entities/project/blockKinds';
import { overviewOf } from '@/entities/project/navigation';
import { go, usePlace, useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import {
  BlockLink,
  BlockRow,
  BlockTable,
  NoValue,
  problemsOf,
  TimeCell,
  timeOf,
  useReportRow,
  type Column,
  type RowValues,
  type TableRow,
} from '@/features/blocks/BlockTable';
import { FROM_DATA } from '@/features/options/option';
import {
  useLsfView,
  useObservationDescription,
  useObservationSampling,
  usePartDescription,
  usePsfView,
  type LsfAt,
} from '@/shared/api/queries';
import { inSentence, significant } from '@/shared/lib/format';
import { hasError } from '@/shared/lib/problems';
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

const OBSERVATION_COLUMNS: Column[] = [
  { key: 'name', title: 'Observation', by: 'name' },
  { key: 'kind', title: 'Kind', by: 'kind' },
  { key: 'pixels', title: 'Pixels', by: 'the number of pixels', numeric: true },
  { key: 'channels', title: 'Channels', by: 'the number of channels', numeric: true },
  { key: 'psf', title: 'PSF', by: 'the FWHM of the PSF' },
  { key: 'lsf', title: 'LSF', by: 'the FWHM of the LSF' },
  { key: 'noise', title: 'Noise', by: 'the noise added to mock data' },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

// The columns of the shared parts of each kind: their size is the FWHM of
// a PSF or an LSF, the level of a noise
const PART_COLUMNS: Record<Exclude<Folder, 'observations'>, Column[]> = {
  psfs: partColumns('PSF', 'Size', 'the FWHM of the PSF'),
  lsfs: partColumns('LSF', 'Width', 'the FWHM of the LSF'),
  noise: partColumns('Noise', 'Level', 'the level of the noise'),
};

function partColumns(title: string, size: string, by: string): Column[] {
  return [
    { key: 'name', title, by: 'name' },
    { key: 'kind', title: 'Kind', by: 'kind' },
    { key: 'size', title: size, by, numeric: true },
    { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
  ];
}

export function ObservationsOverview() {
  const project = useProjectPath();
  const { screen } = usePlace();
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
        <BlockTable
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
        </BlockTable>
      ) : (
        // (one table of each kind: its order and its rows its own)
        <BlockTable
          key={folder}
          id={folder}
          columns={PART_COLUMNS[folder]}
          names={names}
          none={`No ${inSentence(tab.title)} yet`}
        >
          {(row) => (
            <PartRow
              project={project}
              folder={folder}
              defs={defs}
              modified={modifiedOf(row.name)}
              {...row}
            />
          )}
        </BlockTable>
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
  onValues,
}: {
  project: string;
  // The blocks of the project, by folder
  pieces: Record<string, string[]>;
  defs: Defs | undefined;
  // When its file last changed (ISO 8601; null: not known)
  modified: string | null;
} & TableRow) {
  const options = usePiece(project, 'observations', name).data?.content;
  const title = (family: string, type: unknown) => titleOf(defs, family, String(type));
  // (the block of the project that a part names; null: none, or given in
  // place)
  const named = (folder: string, value: unknown) =>
    typeof value === 'string' && (pieces[folder] ?? []).includes(value) ? value : null;

  // (its PSF, LSF and noise: of the project, or given in place; its LSF at
  // the rest of the observation, which its widths of wavelength or
  // frequency need, and of its channels, which those in channels do)
  const instrument = options ? objectAt(options, 'instrument') : {};
  const psfPiece = usePiece(project, 'psfs', named('psfs', instrument.psf)).data?.content;
  const lsfPiece = usePiece(project, 'lsfs', named('lsfs', instrument.lsf)).data?.content;
  const noisePiece = usePiece(project, 'noise', named('noise', options?.noise)).data?.content;
  const psfOptions = isObject(instrument.psf) ? instrument.psf : psfPiece;
  const lsfOptions = isObject(instrument.lsf) ? instrument.lsf : lsfPiece;
  const noiseOptions = isObject(options?.noise) ? options.noise : noisePiece;
  const pieceOptions = [psfPiece, lsfPiece, noisePiece];
  const rest = textAt(objectAt(options ?? {}, 'spectral'), 'rest');
  const channel = useObservationSampling(project, options, pieceOptions).data?.channels?.step;
  const psf = usePartSize(project, 'psf', psfOptions);
  const lsf = usePartSize(project, 'lsf', lsfOptions, {
    rest,
    channel: channel === undefined ? null : Math.abs(channel),
  });

  const none = <NoValue reading={options === undefined} />;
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
  const described = useObservationDescription(project, options, pieceOptions);
  const problems = problemsOf({ ...described, data: described.data?.problems });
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
    <BlockRow project={project} folder="observations" name={name} focus={focus} problems={problems}>
      <td>{kindTitle ?? none}</td>
      <NumberCell>{pixels?.join(' × ') ?? unsized('size')}</NumberCell>
      <NumberCell>{channels ?? unsized('spectral')}</NumberCell>
      <PartCell
        folder="psfs"
        value={instrument.psf}
        exists={named('psfs', instrument.psf) !== null}
        text={psfText ?? none}
        tip={hasError(problems) ? null : psf.error}
      />
      <PartCell
        folder="lsfs"
        value={instrument.lsf}
        exists={named('lsfs', instrument.lsf) !== null}
        text={lsfText ?? none}
        tip={hasError(problems) ? null : lsf.error}
      />
      <PartCell
        folder="noise"
        value={options?.noise}
        exists={named('noise', options?.noise) !== null}
        text={noiseText ?? none}
      />
      <TimeCell time={modified} />
    </BlockRow>
  );
}

// A PSF, LSF or noise of an observation: what it is in a few words, and,
// if it is shared, a link to its block
// (of one it names that the project does not have, the name alone)
function PartCell({
  folder,
  value,
  exists,
  text,
  tip,
}: {
  folder: BlockFolder;
  value: unknown;
  exists: boolean;
  text: ReactNode;
  tip?: string | null;
}) {
  return (
    <td title={tip ?? undefined}>
      <span className={styles.part}>
        {(typeof value !== 'string' || exists) && text}
        {typeof value === 'string' && <BlockLink folder={folder} name={value} exists={exists} />}
      </span>
    </td>
  );
}

// A PSF or an LSF of an observation in a few words, its kind and its size
// (e.g. 'Gaussian 3.53″'), of its options (of the project, if it has the
// block it names, or in place); '…' while they are read, none if it has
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

// (modified: when its file last changed, ISO 8601; null: not known)
function PartRow({
  project,
  folder,
  name,
  defs,
  modified,
  focus,
  onValues,
}: {
  project: string;
  folder: Exclude<Folder, 'observations'>;
  defs: Defs | undefined;
  modified: string | null;
} & TableRow) {
  const options = usePiece(project, folder, name).data?.content;
  const family = folder === 'psfs' ? 'psf' : folder === 'lsfs' ? 'lsf' : 'noise';
  // (of an LSF, as its widths give it: at no rest, which those of
  // wavelength or frequency cannot be drawn at)
  const drawn = usePartSize(project, family === 'noise' ? null : family, options);
  const size = family === 'noise' ? noiseLevel(options) : drawn;
  const none = <NoValue reading={options === undefined} />;
  const described = usePartDescription(project, family, options);
  const problems = problemsOf({ ...described, data: described.data?.problems });
  const kindTitle =
    options && typeof options.type === 'string' ? titleOf(defs, family, options.type) : null;
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({ name, kind: kindTitle, size: size.value, modified: time }),
    [name, kindTitle, size.value, time],
  );
  useReportRow(name, row, onValues);
  return (
    <BlockRow project={project} folder={folder} name={name} focus={focus} problems={problems}>
      <td>{kindTitle ?? none}</td>
      <NumberCell title={(!hasError(problems) && size.error) || undefined}>
        {size.text ?? none}
      </NumberCell>
      <TimeCell time={modified} />
    </BlockRow>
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

// The size of a PSF or an LSF of its options (none: not read yet; of a
// family of none, nothing), as the server draws it: of a PSF, its FWHM
// (arcsec: one number if round, else its axes; it sorts by the FWHM of
// its area); of an LSF, its FWHM in the unit of its axis (at a rest and
// of channels of a width, if given)
function usePartSize(
  project: string,
  family: 'psf' | 'lsf' | null,
  options: Options | undefined,
  at: Pick<LsfAt, 'rest' | 'channel'> = { rest: null, channel: null },
): Size {
  const drawable = options !== undefined && typeof options.type === 'string';
  const psf = usePsfView(project, options ?? {}, null, drawable && family === 'psf');
  const lsf = useLsfView(
    project,
    options ?? {},
    { ...at, step: null, unit: null },
    drawable && family === 'lsf',
  );
  if (family === 'psf' && drawable) {
    const [major, minor] = psf.data?.axes ?? [];
    if (typeof major === 'number' && typeof minor === 'number') {
      const round = Math.abs(major - minor) <= 0.01 * major;
      return {
        text: round
          ? `${significant(major, 3)}″`
          : `${significant(major, 3)}″ × ${significant(minor, 3)}″`,
        value: Math.sqrt(major * minor),
        error: null,
      };
    }
    return { text: null, value: null, error: psf.error?.message ?? null };
  }
  if (family === 'lsf' && drawable) {
    const fwhm = lsf.data?.fwhm;
    if (typeof fwhm === 'number')
      return { text: `${significant(fwhm, 3)} ${lsf.data?.unit}`, value: fwhm, error: null };
    return { text: null, value: null, error: lsf.error?.message ?? null };
  }
  return NO_SIZE;
}

const NO_SIZE: Size = { text: null, value: null, error: null };

// The level of a noise of its options: the dispersion it is of, or that it
// is of an error map
function noiseLevel(options: Options | undefined): Size {
  if (typeof options?.rms === 'number')
    return { text: significant(options.rms, 3), value: options.rms, error: null };
  if (options?.error != null) return { text: 'error map', value: null, error: null };
  return NO_SIZE;
}
