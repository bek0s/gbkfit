// The screen of a fitter, a block of the project (fitters/<name>) that fits
// name as their fitter (see the library's Fitter). Its sheet: its type, a
// menu of the fitters of the library by family (each with what it is),
// and its options, a row each, by the schema of its type (see OptionRows);
// and the fits that use it. Its picture: the fitters of the library side
// by side, as each declares itself (see the server's /library): what it is
// and gives, whether it evaluates points in batches, what the free
// parameters of its fits take and what it needs; its own marked, another
// chosen by its name. Its problems, as the library finds them, are at
// their options. Its edits are written to its file when saved (also
// Ctrl+S).
import { useDebouncedValue } from '@mantine/hooks';
import { useLibrary } from '@/entities/library/queries';
import {
  retyped,
  typesOf,
  type Defs,
  type Options,
  type TypeChoice,
} from '@/entities/library/schema';
import { openBlock, useProjectPath } from '@/entities/project/place';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { UsedBy } from '@/features/blocks/UsedBy';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import { FitterOptionRows, fitterTypeEntries } from '@/features/options/fitterOptions';
import type { RowsContext } from '@/features/options/OptionRows';
import type { FitterKind } from '@/shared/api/contract';
import { useFitterProblems } from '@/shared/api/queries';
import type { Problem } from '@/shared/lib/problems';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { SheetBlock } from '@/shared/ui/sheet/SheetBlock';
import { Row } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Failure, Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { Table } from '@/shared/ui/table/Table';
import { Faint } from '@/shared/ui/text/Faint';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { Picture } from '@/shared/ui/view/Picture';

export function FitterScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedBlock(project, 'fitters', name);
  const head = useBlockHead(project, 'fitters', name);
  const options = edited.options;
  const defs = edited.defs;
  // (its problems, as its options settle)
  const [settled] = useDebouncedValue(options, 300);
  const described = useFitterProblems(project, settled);
  const problems: Problem[] = described.data ?? [];
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  const types = typesOf(defs, 'fitter');
  const type = typeof options?.type === 'string' ? options.type : null;
  const ctx: RowsContext | null = defs
    ? {
        defs,
        project,
        blocks: edited.blocks,
        openBlock,
      }
    : null;
  return (
    <ProblemsProvider problems={problems}>
      <section className="screen ft-screen">
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        {edited.error && <Failure className="screen-error">{edited.error.message}</Failure>}
        {!options || !ctx || !defs ? (
          <Note className="screen-error">Reading the fitter…</Note>
        ) : (
          <SheetLayout
            sheet={
              <Sheet label="The fitter">
                <TypeRow
                  options={options}
                  types={types}
                  kinds={kinds}
                  defs={defs}
                  onChange={edited.set}
                />
                <Section id="ft-options" title="Options">
                  <FitterOptionRows ctx={ctx} options={options} path={[]} onChange={edited.set} />
                </Section>
                <UsedBy project={project} folder="fitters" name={name} />
              </Sheet>
            }
            picture={
              <FitterKinds
                kinds={kinds}
                types={types}
                current={type}
                onChoose={(chosen) =>
                  chosen !== type && edited.set(retyped(defs, 'fitter', options, chosen))
                }
              />
            }
          />
        )}
      </section>
    </ProblemsProvider>
  );
}

// Its type: a menu of the fitters of the library, by family, each with
// what it is; another keeps the options that it has too
function TypeRow({
  options,
  types,
  kinds,
  defs,
  onChange,
}: {
  options: Options;
  types: TypeChoice[];
  kinds: FitterKind[];
  defs: Defs;
  onChange: (options: Options) => void;
}) {
  const current = types.find((t) => t.value === options.type);
  return (
    <SheetBlock id="ft-type">
      <ProblemField path={[]} label="The fitter">
        <Row
          heading
          label="Fitter"
          control={
            <ChoiceBox
              label="Its type"
              text={current?.label ?? String(options.type ?? 'Choose')}
              title={current?.description}
              width={368}
              searchable
              entries={fitterTypeEntries(kinds, types, defs, options, onChange)}
            />
          }
        />
      </ProblemField>
    </SheetBlock>
  );
}

// The fitters of the library side by side, by family, as each declares
// itself; its own marked, another chosen by its name
function FitterKinds({
  kinds,
  types,
  current,
  onChoose,
}: {
  kinds: FitterKind[];
  types: TypeChoice[];
  current: string | null;
  onChoose: (type: string) => void;
}) {
  const yes = (value: boolean) => (value ? 'yes' : <Faint>no</Faint>);
  return (
    <Picture label="The fitters">
      <div className="ft-picture">
        <FigureTitle title="Choose a fitter" />
        <Table className="ft-kinds">
          <thead>
            <tr>
              <th>Fitter</th>
              <th>Family</th>
              <th>Posterior</th>
              <th>Evidence</th>
              <th title="Whether it evaluates points at once, which workers share">Parallel</th>
              <th title="The properties of the free parameters (in their params block) that it reads">
                Numbers of a free parameter
              </th>
              <th>Needs</th>
            </tr>
          </thead>
          <tbody>
            {kinds.map((kind) => {
              const choice = types.find((t) => t.value === kind.type);
              const needs = [
                ...kind.needs,
                ...(kind.min_free > 1 ? [`at least ${kind.min_free} free parameters`] : []),
              ];
              return (
                <tr key={kind.type} aria-current={kind.type === current || undefined}>
                  <td>
                    <button
                      type="button"
                      className="ft-name"
                      title={[kind.type, choice?.description].filter(Boolean).join('\n')}
                      onClick={() => onChoose(kind.type)}
                    >
                      {choice?.label ?? kind.type}
                    </button>
                  </td>
                  <td>{kind.family_title}</td>
                  <td>{yes(kind.provides.includes('posterior'))}</td>
                  <td>{yes(kind.provides.includes('evidence'))}</td>
                  <td>{yes(kind.is_batched)}</td>
                  <td>{kind.properties ? kind.properties.join(', ') : 'those of its optimizer'}</td>
                  <td>{needs.length ? needs.join(', ') : <Faint>–</Faint>}</td>
                </tr>
              );
            })}
          </tbody>
        </Table>
      </div>
    </Picture>
  );
}
