// A noise model, a block of the project (noise/<name>): the noise that
// the mock data of the observations that name it take (see the library's
// Noise). Its sheet: its type, then the rows of its options, as an
// observation edits a noise of its own (see Instrument: the form of its
// type, e.g. by an RMS or an error map, and what correlates it), each the
// home of its problems, as the library finds them; and the blocks that
// name it. Its picture is an example of it (see NoiseExample). Its edits
// are written to its file when saved (also Ctrl+S).
import { useDebouncedValue } from '@mantine/hooks';
import { usePartDescription } from '../../api/queries';
import {
  hasError,
  ProblemField,
  ProblemsProvider,
  problemText,
  type Problem,
} from '../../components/Problems';
import { retyped, typesOf, type Options } from '../../components/schema';
import { Section } from '../../components/ui/section';
import { ChoiceBox, Row } from '../../components/ui/rows';
import { Sheet, SheetLayout } from '../../components/ui/sheet';
import { useBlockHead } from '../../shell/BlockMenu';
import { ScreenHead } from '../../shell/ScreenHead';
import { UsedBy } from '../../shell/UsedBy';
import { useStudio } from '../../studio';
import { useEditedBlock } from '../editing';
import { OwnRows } from './Instrument';
import { NoiseExample } from './NoiseExample';
import type { RowsContext } from '../../components/OptionRows';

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
    ...(described.error
      ? [{ severity: 'error' as const, path: [], message: problemText(described.error.message) }]
      : []),
  ];
  const ctx: RowsContext | null = defs
    ? {
        defs,
        project: root,
        blocks: edited.blocks,
        openBlock: (folder, block) => go({ kind: 'block', folder, name: block }),
      }
    : null;
  if (project === null) return null;
  return (
    <ProblemsProvider problems={problems}>
      <section className="screen nz-screen">
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        {edited.error && <p className="error screen-error">{edited.error.message}</p>}
        {!options || !ctx ? (
          <p className="note screen-error">Reading the noise model…</p>
        ) : (
          <SheetLayout
            sheet={
              <Sheet label="The noise model">
                <Section id="noise-options" title="Noise model" note="in the unit of the data">
                  <ProblemField path={[]} label="Options">
                    <TypeRow ctx={ctx} value={options} onChange={edited.set} />
                    <OwnRows
                      ctx={ctx}
                      family="noise"
                      path={[]}
                      value={options}
                      onChange={edited.set}
                    />
                  </ProblemField>
                </Section>
                <UsedBy path={edited.path} />
              </Sheet>
            }
            // (its options as they settle)
            picture={
              <NoiseExample
                project={root}
                options={settled ?? options}
                canDraw={
                  described.data === undefined || described.isPlaceholderData
                    ? null
                    : !hasError(problems)
                }
              />
            }
          />
        )}
      </section>
    </ProblemsProvider>
  );
}

// Its kind, a choice of the noises of the library (the options of the new
// one the library's start of it, those it shares with the old kept)
function TypeRow({
  ctx,
  value,
  onChange,
}: {
  ctx: RowsContext;
  value: Options;
  onChange: (value: Options) => void;
}) {
  const types = typesOf(ctx.defs, 'noise');
  const type = types.find((t) => t.value === value.type);
  return (
    <ProblemField path={['type']} label="Kind">
      <Row
        title="Kind"
        box={
          <ChoiceBox
            label="The kind of the noise"
            text={type?.label ?? String(value.type ?? 'none')}
            title={type?.description}
            entries={types.map((t) => ({
              label: t.label,
              description: t.description,
              current: t.value === value.type,
              onClick: () =>
                t.value !== value.type && onChange(retyped(ctx.defs, 'noise', value, t.value)),
            }))}
          />
        }
      />
    </ProblemField>
  );
}
