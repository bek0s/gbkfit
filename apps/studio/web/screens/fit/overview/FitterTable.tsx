// The fitters that the fits of a project can share. A row has the type of the fitter and its
// family, the options that are set, how many fits use it, and when its file was last changed.
import { useMemo } from 'react';
import { useFitterDescription } from '@/entities/fit/queries';
import { useDefs, useLibrary } from '@/entities/library/queries';
import { titleOf, type Defs } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { useProject, useReferences } from '@/entities/project/queries';
import { fitterOptionsText } from '@/features/options/fitterOptions';
import {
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
import { NumberCell } from '@/shared/ui/table/Table';
import { Cut } from '@/shared/ui/text/Cut';

const FITTER_COLUMNS: TableColumn[] = [
  { key: 'name', title: 'Fitter', by: 'name' },
  { key: 'type', title: 'Type', by: 'type' },
  { key: 'kind', title: 'Kind', by: 'kind of fitter' },
  { key: 'options', title: 'Options given', by: 'the options given' },
  { key: 'used', title: 'Used by', by: 'the number of fits that use it', numeric: true },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function FitterTable({ project, names }: { project: string; names: string[] }) {
  const info = useProject(project).data;
  const defs = useDefs();
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  return (
    <PieceTable id="fitters" columns={FITTER_COLUMNS} names={names} none="No fitters yet">
      {(row) => (
        <FitterRow
          project={project}
          defs={defs}
          kindOf={(type) => kinds.find((k) => k.type === type)?.family_title ?? null}
          modified={info?.pieceOf('fitters', row.name)?.modified ?? null}
          {...row}
        />
      )}
    </PieceTable>
  );
}

// The most characters of the list of the options of a fitter
const OPTIONS_CAP = 48;

function FitterRow({
  project,
  name,
  defs,
  kindOf,
  modified,
  focus,
  isSortedByDescribed,
  onValues,
}: {
  project: string;
  defs: Defs | undefined;
  // The title of the family of a type of fitter
  kindOf: (type: string) => string | null;
  modified: string | null;
} & TableRow) {
  const piece = usePiece(project, 'fitters', name);
  const options = piece.data?.content;
  const { ref, isDescribed } = useRowDescribed({ isSortedByDescribed });
  const described = useFitterDescription(
    options && isDescribed ? { project, content: options } : null,
  );
  const problems = rowProblems(piece, described);
  const uses =
    useReferences(project, 'fitters', name)?.filter((r) => r.folder === 'setups').length ?? null;
  const type = typeof options?.type === 'string' ? options.type : null;
  const typeTitle = type ? titleOf(defs, 'fitter', type) : null;
  const kind = type ? kindOf(type) : null;
  const given = options ? fitterOptionsText(defs, options) : null;
  const time = timeOf(modified);
  const row = useMemo<RowValues>(
    () => ({ name, type: typeTitle, kind, options: given, used: uses, modified: time }),
    [name, typeTitle, kind, given, uses, time],
  );
  useReportRow(name, row, onValues);
  const none = <NoValue reading={piece.isPending} />;
  return (
    <PieceRow
      ref={ref}
      project={project}
      folder="fitters"
      name={name}
      focus={focus}
      problems={problems}
    >
      <td>{typeTitle ?? none}</td>
      <td>{kind ?? none}</td>
      <td>{given ? <Cut max={OPTIONS_CAP} title={given} /> : none}</td>
      <NumberCell>{uses ?? none}</NumberCell>
      <TimeCell time={modified} />
    </PieceRow>
  );
}
