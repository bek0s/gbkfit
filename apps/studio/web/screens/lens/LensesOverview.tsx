// The lenses of the project at a glance, the screen of the section before
// any lens is opened: one row each (see PieceRow), with its pieces (their
// kinds; their names on hover), its redshift and that of the source its
// quoted strengths are of, how many parameters it has, and when its file
// last changed; a sign after its name says the worst of its problems,
// all of them on hover. What the library says of it (its parameters and
// problems) is of the lens as saved. A click on the head of a column
// sorts by it, as the page remembers.
import { useMemo } from 'react';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { useLensDescription } from '@/entities/lens/queries';
import { useDefs } from '@/entities/library/queries';
import { titleOf, type Defs } from '@/entities/library/schema';
import { useProjectPath } from '@/entities/location/pageLocation';
import { usePiece } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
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
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';

const COLUMNS: TableColumn[] = [
  { key: 'name', title: 'Lens', by: 'name' },
  { key: 'pieces', title: 'Pieces', by: 'pieces' },
  { key: 'redshift', title: 'Redshift', by: 'redshift', numeric: true },
  { key: 'source', title: 'Source redshift', by: 'the redshift of the source', numeric: true },
  {
    key: 'parameters',
    title: 'Parameters',
    by: 'the number of parameters',
    numeric: true,
    isDescribed: true,
  },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function LensesOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const defs = useDefs();
  return (
    <ScreenFrame>
      <PieceTable
        id="lenses"
        columns={COLUMNS}
        names={info?.names.lenses ?? []}
        none="No lenses yet"
      >
        {(row) => (
          <LensRow
            project={project}
            defs={defs}
            modified={info?.pieceOf('lenses', row.name)?.modified ?? null}
            {...row}
          />
        )}
      </PieceTable>
    </ScreenFrame>
  );
}

// (modified: when its file last changed, ISO 8601; null: not known)
function LensRow({
  project,
  name,
  defs,
  modified,
  focus,
  isSortedByDescribed,
  onValues,
}: { project: string; defs: Defs | undefined; modified: string | null } & TableRow) {
  const piece = usePiece(project, 'lenses', name);
  const options = piece.data?.content;
  const { ref, isDescribed } = useRowDescribed({ isSortedByDescribed });
  const described = useLensDescription(
    options && isDescribed ? { project, content: options } : null,
  );
  const params = described.isCurrent ? described.data?.parameters : undefined;
  const problems = rowProblems(piece, described);
  const none = <NoValue reading={piece.isPending} />;

  const pieces = piecesOf(options ?? {});
  const kinds = pieces.map((p) => titleOf(defs, 'lens_piece', String(p.type)));
  const redshift = typeof options?.redshift === 'number' ? options.redshift : null;
  const source = typeof options?.source_redshift === 'number' ? options.source_redshift : null;
  // (what the row sorts by)
  const time = timeOf(modified);
  const kindsText = kinds.join(', ') || null;
  const row = useMemo<RowValues>(
    () => ({
      name,
      pieces: kindsText,
      redshift,
      source,
      parameters: params?.length ?? null,
      modified: time,
    }),
    [name, kindsText, redshift, source, params?.length, time],
  );
  useReportRow(name, row, onValues);
  return (
    <PieceRow
      ref={ref}
      project={project}
      folder="lenses"
      name={name}
      focus={focus}
      problems={problems}
    >
      <td title={pieces.map((p) => pieceName(p)).join('\n') || undefined}>{kindsText ?? none}</td>
      <NumberCell>{redshift ?? none}</NumberCell>
      <NumberCell>{source ?? none}</NumberCell>
      <NumberCell>
        {params?.length ?? <NoValue reading={!piece.isError && !described.isError} />}
      </NumberCell>
      <TimeCell time={modified} />
    </PieceRow>
  );
}
