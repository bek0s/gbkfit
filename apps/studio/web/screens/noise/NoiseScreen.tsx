// A noise model, a piece of the project (noise/<name>): the noise that
// the mock data of the observations that name it take (see the library's
// Noise). Its sheet: its type, then the rows of its options, as an
// observation edits a noise of its own (see Instrument: the form of its
// type, e.g. by an RMS or an error map, and what correlates it), each the
// home of its problems, as the library finds them; and the pieces that
// name it. Its picture is an example of it (see NoiseExample). Its edits
// are written to its file when saved (also Ctrl+S).
import { useProjectPath } from '@/entities/location/pageLocation';
import { useNoiseDescription } from '@/entities/observation/queries';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import { OptionsContext } from '@/features/options/context';
import { PieceOptions } from '@/features/options/PieceOptions';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { UsedBy } from '@/features/pieces/UsedBy';
import { hasError } from '@/shared/lib/problems';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { NoiseExample } from './NoiseExample';

export function NoiseScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedPiece(project, 'noise', name);
  const head = usePieceHead(project, 'noise', name);
  const { options, defs } = edited;
  // (its problems, as its options settle)
  const settled = useSettled(options, 300);
  const described = useNoiseDescription(settled ? { project, content: settled } : null);
  return (
    <ProblemsProvider problems={described.problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        <ScreenState
          error={edited.error?.message}
          reading={!(options && defs) && 'the noise model'}
        />
        {options && defs && (
          <SheetLayout
            sheet={
              <OptionsContext value={{ defs, pieces: edited.pieces }}>
                <Sheet label="The noise model">
                  <Section id="noise-options" title="Noise model" note="in the unit of the data">
                    <PieceOptions
                      family="noise"
                      typeTitle="Kind"
                      value={options}
                      onChange={edited.set}
                    />
                  </Section>
                  <UsedBy project={project} folder="noise" name={name} />
                </Sheet>
              </OptionsContext>
            }
            // (its options as they settle)
            picture={
              <NoiseExample
                project={project}
                options={settled ?? options}
                canDraw={described.isCurrent ? !hasError(described.problems) : null}
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}
