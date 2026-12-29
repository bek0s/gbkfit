// A noise model, a block of the project (noise/<name>): the noise that
// the mock data of the observations that name it take (see the library's
// Noise). Its sheet: its type, then the rows of its options, as an
// observation edits a noise of its own (see Instrument: the form of its
// type, e.g. by an RMS or an error map, and what correlates it), each the
// home of its problems, as the library finds them; and the blocks that
// name it. Its picture is an example of it (see NoiseExample). Its edits
// are written to its file when saved (also Ctrl+S).
import { useDebouncedValue } from '@mantine/hooks';
import { retyped, typesOf, type Options } from '@/entities/library/schema';
import { openBlock, useProjectPath } from '@/entities/project/place';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { UsedBy } from '@/features/blocks/UsedBy';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import type { RowsContext } from '@/features/options/OptionRows';
import { OwnRows } from '@/features/options/OwnRows';
import { usePartDescription } from '@/shared/api/queries';
import { hasError, type Problem } from '@/shared/lib/problems';
import { Select } from '@/shared/ui/field/Select';
import { Row } from '@/shared/ui/sheet/Row';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Failure, Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { NoiseExample } from './NoiseExample';

export function NoiseScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedBlock(project, 'noise', name);
  const head = useBlockHead(project, 'noise', name);
  const { options, defs } = edited;
  // (its problems, as its options settle; a failure to describe them is
  // one more, at its options)
  const [settled] = useDebouncedValue(options, 300);
  const described = usePartDescription(project, 'noise', settled);
  const problems: Problem[] = [
    ...(described.data?.problems ?? []),
    ...(described.error
      ? [{ severity: 'error' as const, path: [], message: described.error.message }]
      : []),
  ];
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
      <section className="screen nz-screen">
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        {edited.error && <Failure className="screen-error">{edited.error.message}</Failure>}
        {!options || !ctx ? (
          <Note className="screen-error">Reading the noise model…</Note>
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
                <UsedBy project={project} folder="noise" name={name} />
              </Sheet>
            }
            // (its options as they settle)
            picture={
              <NoiseExample
                project={project}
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
        label="Kind"
        control={
          <Select
            label="The kind of the noise"
            title={type?.description}
            value={typeof value.type === 'string' ? value.type : null}
            options={types}
            onChange={(next) => onChange(retyped(ctx.defs, 'noise', value, next))}
          />
        }
      />
    </ProblemField>
  );
}
