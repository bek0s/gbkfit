// The datasets of the project at a glance, the screen of the section
// before any dataset is opened: one row each (a click opens it; its menu,
// at its end or of a right click, renames or deletes it), with a small
// picture of it, what it is (its kind), its pixels and channels and their
// size, its beam, the unit of its values (of each map of moments, if
// theirs differ), whether its files are copies that prep edited, and when
// its file last changed; a sign after its name says the worst of its
// problems (see problemsOf), all of them on hover; a long name or unit is
// cut (all of it on hover). A click on the head of a column sorts by it,
// as the page remembers: a pair of numbers (the pixels, their size, the
// beam) by the area it spans.
import { useMemo } from 'react';
import { kept } from '@/entities/dataset/arrays';
import {
  draftOfDataset,
  isReading,
  kindOfType,
  NO_DRAFT,
  slotTitle,
} from '@/entities/dataset/dataset';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { usePiece } from '@/entities/piece/queries';
import { useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import {
  BlockRow,
  BlockTable,
  NoValue,
  TimeCell,
  timeOf,
  useReportRow,
  type Column,
  type RowValues,
  type TableRow,
} from '@/features/blocks/BlockTable';
import { DatasetThumbnail } from '@/features/viewers/DatasetThumbnail';
import type { ArrayInfo } from '@/shared/api/contract';
import { usePreparation } from '@/shared/api/queries';
import { significant } from '@/shared/lib/format';
import { hasError } from '@/shared/lib/problems';
import { unitText } from '@/shared/lib/units';
import { NumberCell } from '@/shared/ui/table/Table';
import { Cut } from '@/shared/ui/text/Cut';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import { useDatasetProblems, useDatasetTitle, useResolved } from './useDatasetDraft';

// The columns, by the key of the value of a row that sorts by each, and
// what that value is
const COLUMNS: Column[] = [
  { key: 'name', title: 'Dataset', by: 'name' },
  { key: 'kind', title: 'Kind', by: 'kind' },
  { key: 'pixels', title: 'Pixels', by: 'the number of pixels', numeric: true },
  { key: 'pixelSize', title: 'Pixel size', by: 'the area of a pixel', numeric: true },
  { key: 'channels', title: 'Channels', by: 'the number of channels', numeric: true },
  { key: 'beam', title: 'Beam', by: 'the area of the beam', numeric: true },
  { key: 'unit', title: 'Unit', by: 'unit' },
  { key: 'prepared', title: 'Edited copy', by: 'whether its files are edited copies' },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

// The longest unit shown whole (characters)
const UNIT_CAP = 20;

export function DatasetsOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  return (
    <ScreenFrame>
      <BlockTable
        id="datasets"
        columns={COLUMNS}
        names={info?.names.datasets ?? []}
        none="No datasets yet"
      >
        {(row) => (
          <DatasetRow
            project={project}
            modified={info?.pieceOf('datasets', row.name)?.modified ?? null}
            {...row}
          />
        )}
      </BlockTable>
    </ScreenFrame>
  );
}

// (modified: when its file last changed, ISO 8601; null: not known)
function DatasetRow({
  project,
  name,
  modified,
  focus,
  onValues,
}: { project: string; modified: string | null } & TableRow) {
  const options = usePiece(project, 'datasets', name).data?.content;
  const kind = kindOfType(options?.type);
  const info = useKindInfo(kind);
  const draft = useMemo(
    () => (info && options ? draftOfDataset(info, options, project) : NO_DRAFT),
    [info, options, project],
  );
  const resolved = useResolved(kind ?? 'cube', draft);
  // (of a dataset of several maps, the first)
  const [key, item] = Object.entries(draft.items)[0] ?? [];
  const array = key === undefined ? undefined : resolved.arrays[key]?.found.data;
  const maps = kind === 'moments' ? Object.keys(draft.items).length : null;
  // (of a kind with no screen, nothing is read)
  const reading =
    options === undefined || (kind !== undefined && (info === undefined || isReading(resolved)));
  const none = <NoValue reading={reading} />;
  const preparation = usePreparation(item?.files.data?.file ?? null);
  const problems = useDatasetProblems(
    project,
    resolved,
    info !== undefined && !isReading(resolved),
  );
  // (the unit of the values: of each map, as given or as its header says,
  // where they differ)
  const units = resolved.slots.flatMap((slot) => {
    const unit = unitText(
      draft.items[slot.key].unit || resolved.arrays[slot.key]?.found.data?.unit,
    );
    return unit ? [{ map: slotTitle(slot), unit }] : [];
  });
  const perMap = new Set(units.map(({ unit }) => unit)).size > 1;
  // (what the row sorts by)
  const kindTitle = useDatasetTitle(options?.type);
  const unit = perMap ? 'per map' : (units[0]?.unit ?? null);
  const [nx, ny, nchannels] = array ? kept(array) : [];
  const [pixels, pixelSize, channelCount, beamSize] = array
    ? [nx * ny, pixelSide(array), kind === 'cube' ? (nchannels ?? null) : null, beamSide(array)]
    : [null, null, null, null];
  const prepared = preparation.isLoading ? null : preparation.data ? 'yes' : 'no';
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({
      name,
      kind: kindTitle,
      pixels,
      pixelSize,
      channels: channelCount,
      beam: beamSize,
      unit,
      prepared,
      modified: time,
    }),
    [name, kindTitle, pixels, pixelSize, channelCount, beamSize, unit, prepared, time],
  );
  useReportRow(name, row, onValues);
  // (one with an error has no picture)
  const pictured = array && !hasError(problems) ? name : null;
  return (
    <BlockRow
      project={project}
      folder="datasets"
      name={name}
      focus={focus}
      problems={problems}
      picture={<DatasetThumbnail project={project} dataset={pictured} label={name} size={26} />}
    >
      <td>
        {kindTitle ?? none}
        {maps !== null && `, ${maps}`}
      </td>
      <NumberCell>{array ? `${nx} × ${ny}` : none}</NumberCell>
      <NumberCell>{array?.step ? pixelSizeText(array.step) : none}</NumberCell>
      <NumberCell>{(array && kind === 'cube' && channels(array)) || none}</NumberCell>
      <NumberCell>{(array && beam(array)) ?? none}</NumberCell>
      <td>
        {perMap ? (
          <span title={units.map(({ map, unit }) => `${map}: ${unit}`).join('\n')}>per map</span>
        ) : unit ? (
          <Cut max={UNIT_CAP} title={unit} />
        ) : array ? (
          'no unit'
        ) : (
          none
        )}
      </td>
      <td>{prepared === 'yes' ? 'yes' : <NoValue reading={prepared === null} />}</td>
      <TimeCell time={modified} />
    </BlockRow>
  );
}

// The side of the square of the area of a pixel on the sky (arcsec; the
// geometric mean of its sides), what the column of their size sorts by
// (null: none known)
function pixelSide(array: ArrayInfo): number | null {
  const [x, y] = array.step ?? [];
  return x === undefined || y === undefined ? null : Math.sqrt(Math.abs(x * y));
}

// The FWHM of the round beam of the area of the beam (arcsec; the
// geometric mean of its axes), what the column of the beam sorts by
// (null: none, or one per channel)
function beamSide(array: ArrayInfo): number | null {
  const { bmaj, bmin } = array.beam ?? {};
  return typeof bmaj === 'number' && typeof bmin === 'number' ? Math.sqrt(bmaj * bmin) : null;
}

// The size of the pixels on the sky (arcsec): one number if they are
// square
function pixelSizeText(step: number[]): string {
  const [x, y] = step.map((value) => significant(Math.abs(value), 3));
  return x === y ? `${x}″` : `${x}″ × ${y}″`;
}

// The channels of a cube, and their width (km/s: the server reads the
// spectral axis as velocities), if it can (null: it has none)
function channels(array: ArrayInfo): string | null {
  const width = array.step?.[2];
  const count = kept(array).at(2);
  if (count === undefined) return null;
  return width === undefined ? `${count}` : `${count} × ${significant(Math.abs(width), 3)} km/s`;
}

// The beam of the data (FWHM, arcsec): its axes, or that it changes from
// channel to channel (null: its header gives none)
function beam(array: ArrayInfo): string | null {
  const { bmaj, bmin } = array.beam ?? {};
  if (Array.isArray(bmaj) || Array.isArray(bmin)) return 'per channel';
  if (typeof bmaj !== 'number' || typeof bmin !== 'number') return null;
  return `${significant(bmaj, 3)}″ × ${significant(bmin, 3)}″`;
}
