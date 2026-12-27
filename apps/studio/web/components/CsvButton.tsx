// What saves a table that a card shows as a CSV file (see csvText).
import { csvText, type Cell } from './csv';
import { save } from './save';

// (name: of the file, without its ending; table: its rows, the first the
// titles of the columns, made as it is saved)
export function CsvButton({ name, table }: { name: string; table: () => Cell[][] }) {
  const file = `${name.replace(/[^\w.-]+/g, '_')}.csv`;
  return (
    <button type="button" className="fx-bd-tool" title={`Save as ${file}, in full precision`} onClick={() => save(new Blob([csvText(table())], { type: 'text/csv' }), file)}>
      Export CSV
    </button>
  );
}
