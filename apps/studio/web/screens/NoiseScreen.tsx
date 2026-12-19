// A noise model, a block of the project (noise/<name>): the noise that
// the mock data of the observations that name it take (see the library's
// Noise). Its sheet: its type, then the rows of its options, as an
// observation edits a noise of its own (see Instrument: the form of its
// type, e.g. by an RMS or an error map, and what correlates it), each the
// home of its problems, as the library finds them; and the blocks that
// name it. Its picture says what its type adds, as the library describes
// it. Its edits are written to its file when saved (also Ctrl+S).
import { useDebouncedValue } from '@mantine/hooks';
import { usePartDescription } from '../api/queries';
import { ProblemCounter, ProblemField, ProblemsProvider, problemText, type Problem } from '../components/Problems';
import type { Options } from '../components/SchemaForm';
import { Dock, DockSection } from '../components/ui/dock';
import { ChoiceBox, Row } from '../components/ui/rows';
import { SheetLayout } from '../components/ui/sheet';
import { useBlockHead } from '../shell/BlockMenu';
import { SaveControls, ScreenHead } from '../shell/ScreenHead';
import { UsedBy } from '../shell/UsedBy';
import { useStudio } from '../studio';
import { useEditedBlock } from './editing';
import { retyped, titled, typesOf } from './galaxy/schema';
import { OwnRows } from './observation/Instrument';
import type { RowsContext } from './observation/OptionRows';

export function NoiseScreen({ name }: { name: string }) {
  const { project, go } = useStudio();
  const root = project ?? '.';
  const edited = useEditedBlock(root, 'noise', name);
  const head = useBlockHead(root, 'noise', name);
  const { options, defs } = edited;
  // (its problems, as its options settle; a failure to describe them is
  // one more, at its options)
  const [settled] = useDebouncedValue(options, 300);
  const described = usePartDescription(root, 'noise', settled);
  const problems: Problem[] = [
    ...(described.data?.problems ?? []).map((p) => ({ ...p, message: problemText(p.message) })),
    ...(described.error ? [{ severity: 'error' as const, path: [], message: problemText(described.error.message) }] : []),
  ];
  const type = typeof options?.type === 'string' ? titled(defs, 'noise', options.type) : null;
  const ctx: RowsContext | null = defs ? { defs, project: root, blocks: edited.blocks, openBlock: (folder, block) => go({ kind: 'block', folder, name: block }) } : null;
  if (project === null) return null;
  return (
    <ProblemsProvider problems={problems}>
      <section className="screen nz-screen">
        <ScreenHead up="observations" tags={type ? [type.label] : []} title={head.title}>
          <ProblemCounter />
          <SaveControls saving={edited} />
          {head.menu}
        </ScreenHead>
        {edited.error && <p className="error screen-error">{edited.error.message}</p>}
        {!options || !ctx ? (
          <p className="note screen-error">Reading the noise model…</p>
        ) : (
          <SheetLayout
            className="nz-body"
            width={400}
            sheet={
              <Dock label="The noise model">
                <DockSection id="noise-options" title="Options">
                  <ProblemField path={[]} label="Options">
                    <div className="sh-rows ob-sheet nz-rows">
                      <TypeRow ctx={ctx} value={options} onChange={edited.set} />
                      <OwnRows ctx={ctx} family="noise" path={[]} value={options} onChange={edited.set} />
                    </div>
                  </ProblemField>
                </DockSection>
                <UsedBy path={edited.path} />
              </Dock>
            }
            picture={
              <div className="nz-view">
                {type?.description && (
                  <div className="nz-about">
                    <b>{type.label}</b>
                    <p>{type.description}</p>
                  </div>
                )}
              </div>
            }
          />
        )}
      </section>
    </ProblemsProvider>
  );
}

// Its type, a choice of the noises of the library (the options of the new
// one the library's start of it, those it shares with the old kept)
function TypeRow({ ctx, value, onChange }: { ctx: RowsContext; value: Options; onChange: (value: Options) => void }) {
  const types = typesOf(ctx.defs, 'noise');
  const text = types.find((t) => t.value === value.type)?.label ?? String(value.type ?? 'none');
  return (
    <ProblemField path={['type']} label="Type">
      <Row
        title="Type"
        wide
        box={<ChoiceBox label="The type of the noise" text={text} width={300} entries={types.map((t) => ({ label: t.label, description: t.description, current: t.value === value.type, onClick: () => t.value !== value.type && onChange(retyped(ctx.defs, 'noise', value, t.value)) }))} />}
      />
    </ProblemField>
  );
}
