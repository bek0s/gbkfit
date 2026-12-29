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
import { useInViewport } from '@mantine/hooks';
import { useMemo } from 'react';
import { kept } from '@/entities/dataset/arrays';
import { checkedDataset } from '@/entities/dataset/checked';
import { kindOfType, slotTitle } from '@/entities/dataset/kinds';
import { draftOfDataset } from '@/entities/dataset/options';
import { DATASET_CHECKS } from '@/entities/dataset/queries';
import { isReading } from '@/entities/dataset/resolved';
import { useDatasetTitle } from '@/entities/dataset/useDatasetTitle';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import type { Options } from '@/entities/library/schema';
import { useCheck } from '@/entities/piece/checks';
import { usePiecesOf } from '@/entities/piece/queries';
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
import type { DataArray } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import { hasError, type Problem } from '@/shared/lib/problems';
import { unitText } from '@/shared/lib/units';
import { NumberCell } from '@/shared/ui/table/Table';
import { Cut } from '@/shared/ui/text/Cut';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';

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

const NO_PROBLEMS: readonly Problem[] = [];

// The longest unit shown whole (characters)
const UNIT_CAP = 20;

export function DatasetsOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const pieces = usePiecesOf(project, 'datasets');
  const datasets = useMemo(
    () => new Map(pieces?.map(({ name, content }) => [name, content])),
    [pieces],
  );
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
            options={datasets.get(row.name)}
            modified={info?.pieceOf('datasets', row.name)?.modified ?? null}
            {...row}
          />
        )}
      </BlockTable>
    </ScreenFrame>
  );
}

function DatasetRow({
  project,
  name,
  options,
  modified,
  focus,
  onValues,
}: {
  project: string;
  // (undefined: not read yet, or they cannot be)
  options: Options | undefined;
  // When its file last changed (ISO 8601; null: not known)
  modified: string | null;
} & TableRow) {
  const { ref, inViewport } = useInViewport<HTMLTableRowElement>();
  const check = useCheck(DATASET_CHECKS, project, name, inViewport);
  const kind = kindOfType(options?.type);
  const info = useKindInfo(kind);
  const draft = useMemo(
    () => (info && options ? draftOfDataset(info, options, project) : undefined),
    [info, options, project],
  );
  // (undefined: not read yet, or of a kind with no screen)
  const dataset = useMemo(
    () => info && draft && checkedDataset(info, draft, check),
    [info, draft, check],
  );
  const items = Object.keys(draft?.items ?? {});
  const maps = kind === 'moments' ? items.length : null;
  // (of a dataset of several maps, the first)
  const array = dataset?.arrays[items[0]]?.found.data;
  const reading =
    options === undefined || (kind !== undefined && (dataset === undefined || isReading(dataset)));
  const none = <NoValue reading={reading} />;
  const problems = dataset?.problems ?? NO_PROBLEMS;
  // (the unit of the values: of each map, as given or as its header says,
  // where they differ)
  const units = dataset
    ? dataset.slots.flatMap((slot) => {
        const given = dataset.draft.items[slot.key].unit;
        const unit = unitText(given || dataset.arrays[slot.key]?.found.data?.unit);
        return unit ? [{ map: slotTitle(slot), unit }] : [];
      })
    : [];
  const perMap = new Set(units.map(({ unit }) => unit)).size > 1;
  // (what the row sorts by)
  const kindTitle = useDatasetTitle(options?.type);
  const unit = perMap ? 'per map' : (units[0]?.unit ?? null);
  const [nx, ny, nchannels] = array ? kept(array) : [];
  const [pixels, pixelSize, channelCount, beamSize] = array
    ? [nx * ny, pixelSide(array), kind === 'cube' ? (nchannels ?? null) : null, beamSide(array)]
    : [null, null, null, null];
  const isPrepared = dataset ? dataset.isPrepared : false;
  const prepared = isPrepared === undefined ? null : isPrepared ? 'yes' : 'no';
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
  // (one with an error has no picture; of the others, those on the screen)
  const isPictured = inViewport && array !== undefined && !hasError(problems);
  return (
    <BlockRow
      ref={ref}
      project={project}
      folder="datasets"
      name={name}
      focus={focus}
      problems={problems}
      picture={
        <DatasetThumbnail
          project={project}
          dataset={isPictured ? name : null}
          label={name}
          size={26}
        />
      }
    >
      <td>
        {kindTitle ?? none}
        {maps !== null && `, ${maps}`}
      </td>
      <NumberCell>{array ? `${nx} × ${ny}` : none}</NumberCell>
      <NumberCell>{array?.pixel_scale ? pixelSizeText(array.pixel_scale) : none}</NumberCell>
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
function pixelSide({ pixel_scale: scale }: DataArray): number | null {
  return scale && Math.sqrt(Math.abs(scale[0] * scale[1]));
}

// The FWHM of the round beam of the area of the beam (arcsec; the
// geometric mean of its axes), what the column of the beam sorts by
// (null: none, or one per channel)
function beamSide({ beam }: DataArray): number | null {
  return beam && Math.sqrt(beam.bmaj * beam.bmin);
}

// The size of the pixels on the sky (arcsec): one number if they are
// square
function pixelSizeText(scale: number[]): string {
  const [x, y] = scale.map((value) => significant(Math.abs(value), 3));
  return x === y ? `${x}″` : `${x}″ × ${y}″`;
}

// The channels of a cube, and their width, if their velocities are known
// (null: it has none)
function channels(array: DataArray): string | null {
  const width = array.velocities?.width;
  const count = kept(array).at(2);
  if (count === undefined) return null;
  return width === undefined ? `${count}` : `${count} × ${significant(Math.abs(width), 3)} km/s`;
}

// The beam of the data (FWHM, arcsec): its axes, or that it changes from
// channel to channel (null: its header gives none)
function beam({ beam, channel_beams: beams }: DataArray): string | null {
  if (beams.length > 0) return 'per channel';
  return beam && `${significant(beam.bmaj, 3)}″ × ${significant(beam.bmin, 3)}″`;
}
