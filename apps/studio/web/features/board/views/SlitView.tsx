// The spectra along the slit of an observation. They are drawn as one cut.
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { ContoursTool } from '../ContoursTool';
import { useSlitSpectra } from '../reads';
import { modeOf } from '../residuals';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { CutGroups } from './CutGroups';

export function SlitView(props: ViewProps) {
  const { models, several, state, onState } = props;
  const items = models.map(({ evaluated }) => evaluated.items[0]);
  const [first] = items;
  const hasErrors = first.kinds.includes('error');
  const mode = modeOf(first, state.mode);
  const { diagram, failed } = useSlitSpectra(models, mode);
  // The positions of a slit are in arcsec, if they are known
  const step = models[0].evaluated.slit_positions && 1;
  return (
    <>
      <BoardBar>
        <ContoursTool state={state} onState={onState} hasErrors={hasErrors} />
      </BoardBar>
      <BoardBody
        rolls
        failed={failed}
        caption={captionOf(models, several, state.contours ? { hasErrors } : null)}
      >
        {(room) => (
          <CutGroups
            {...props}
            items={items}
            cuts={[{ key: 'slit', title: 'Along the slit', step }]}
            diagrams={[diagram]}
            mode={mode}
            room={room}
          />
        )}
      </BoardBody>
    </>
  );
}
