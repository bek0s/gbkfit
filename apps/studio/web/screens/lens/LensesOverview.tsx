// The lenses of the project at a glance, the screen of the section before
// any lens is opened: one row each (see BlockRow), with its pieces (their
// kinds; their names on hover), its redshift and that of the source its
// quoted strengths are of, how many parameters it has, and when its file
// last changed; a sign after its name says the worst of its problems,
// all of them on hover. What the library says of it (its parameters and
// problems) is of the lens as saved. A click on the head of a column
// sorts by it, as the page remembers.
import { useMemo } from 'react';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { useDefs } from '@/entities/library/queries';
import { isObject, titleOf, type Defs } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { useProjectPath } from '@/entities/project/place';
import { useBlockPath, useProject } from '@/entities/project/queries';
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
import { useLensDescription } from '@/shared/api/queries';
import type { Problem } from '@/shared/lib/problems';
import { NumberCell } from '@/shared/ui/table/Table';

const COLUMNS: Column[] = [
  { key: 'name', title: 'Lens', by: 'name' },
  { key: 'pieces', title: 'Pieces', by: 'pieces' },
  { key: 'redshift', title: 'Redshift', by: 'redshift', numeric: true },
  { key: 'source', title: 'Source redshift', by: 'the redshift of the source', numeric: true },
  { key: 'parameters', title: 'Parameters', by: 'the number of parameters', numeric: true },
  { key: 'modified', title: 'Modified', by: 'when its file last changed', downFirst: true },
];

export function LensesOverview() {
  const project = useProjectPath();
  const info = useProject(project).data;
  const defs = useDefs();
  return (
    <section className="screen">
      <BlockTable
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
      </BlockTable>
    </section>
  );
}

// (modified: when its file last changed, ISO 8601; null: not known)
function LensRow({
  project,
  name,
  defs,
  modified,
  focus,
  onValues,
}: { project: string; defs: Defs | undefined; modified: string | null } & TableRow) {
  const piece = usePiece(useBlockPath(project, 'lenses', name)).data;
  const options = isObject(piece) ? piece : undefined;
  const description = useLensDescription(project, options);
  const described = description.isSuccess && !description.isPlaceholderData;
  const params = described ? description.data.parameters : null;
  const problems = described ? (description.data.problems as Problem[]) : [];
  const none = <NoValue reading={options === undefined} />;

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
    <BlockRow project={project} folder="lenses" name={name} focus={focus} problems={problems}>
      <td title={pieces.map((p) => pieceName(p)).join('\n') || undefined}>{kindsText ?? none}</td>
      <NumberCell>{redshift ?? none}</NumberCell>
      <NumberCell>{source ?? none}</NumberCell>
      <NumberCell>{params?.length ?? <NoValue reading={!description.isError} />}</NumberCell>
      <TimeCell time={modified} />
    </BlockRow>
  );
}
