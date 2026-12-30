// A response of an instrument, a piece of the project: a PSF, how it spreads the
// light of a point on the sky, or an LSF, along the spectrum. Its options have a
// row each, with sliders, and it is drawn by the server as they change: at its
// own scale, or on the pixels or channels of a size typed or of a piece of the
// project, as a fraction of its peak, linear or logarithmic. Under its options
// are its resolution and the pieces that name it.
import { useState, type ReactNode } from 'react';
import { OptionsContext } from '@/features/options/context';
import { PieceOptions } from '@/features/options/PieceOptions';
import { SPEED } from '@/features/options/sliders';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { UsedBy } from '@/features/pieces/UsedBy';
import type { Options } from '@/shared/lib/options';
import { Segments } from '@/shared/ui/field/Segments';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { Picture } from '@/shared/ui/view/Picture';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { ToolBar } from '@/shared/ui/view/ToolBar';
import type { GridStep } from './drawnOn';
import { DrawnOnTool } from './DrawnOnTool';
import { SCALES, type ResponseScale } from './scale';
import type { EditedResponse } from './useResponse';

const SCALE_OPTIONS = (['linear', 'log'] as const).map((value) => ({
  value,
  label: SCALES[value].label,
}));

// The screen of a response of either family, around its figure and what is said
// of its resolution
export function ResponseScreen({
  response,
  used,
  unit,
  figure,
  resolution,
}: {
  response: EditedResponse;
  // The size of the pixels or the channels it is drawn on, as the server drew it
  used: GridStep;
  // That of the size
  unit: string;
  figure: (options: Options, scale: ResponseScale) => ReactNode;
  resolution: (options: Options) => ReactNode;
}) {
  const { family, project, folder, name, edited, drawn, problems } = response;
  const { options, defs } = edited;
  const [scale, setScale] = useState<ResponseScale>('linear');
  const head = usePieceHead(project, folder, name);
  const title = family.toUpperCase();
  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        <ScreenState
          error={edited.error?.message}
          reading={!(options && drawn && defs) && `the ${title}`}
        />
        {options && drawn && defs && (
          <SheetLayout
            picture={
              <Picture label={`The ${title} drawn`}>
                <ToolBar
                  end={
                    <Segments
                      options={SCALE_OPTIONS}
                      value={scale}
                      label="The scale of its values"
                      onChange={setScale}
                    />
                  }
                >
                  <DrawnOnTool response={response} used={used} unit={unit} />
                </ToolBar>
                {figure(drawn, scale)}
              </Picture>
            }
            sheet={
              <OptionsContext
                value={{ defs, pieces: edited.pieces, units: [SPEED], hasSliders: true }}
              >
                <Sheet label={`The ${title}`}>
                  <Section id={`${family}-options`} title={title}>
                    <PieceOptions
                      family={family}
                      typeTitle="Shape"
                      value={options}
                      onChange={edited.set}
                    />
                  </Section>
                  {resolution(drawn)}
                  <UsedBy project={project} folder={folder} name={name} />
                </Sheet>
              </OptionsContext>
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}
