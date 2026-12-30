// The screen of a noise model, which is the noise in the mock data of the observations that use it
// (see the library's Noise). The sheet has the options, with the problems that the library finds at
// their rows, and the pieces that use the noise model. The picture is an example of the noise (see
// NoiseExample).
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
  // While the options change quickly, only the settled options are described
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
