// The spectra along the slit of an observation: the one cut that they are.
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { ContoursTool } from '../ContoursTool';
import { useSlitSpectra } from '../reads';
import { modeOf } from '../residuals';
import { captionOf } from '../slots';
import type { ViewProps } from '../state';
import { CutBlocks } from './CutBlocks';

export function SlitView(props: ViewProps) {
  const { models, several, state, onState } = props;
  const items = models.map((model) => model.items[0]);
  const [first] = items;
  const hasErrors = first.error !== undefined;
  const mode = modeOf(first, state.mode);
  const diagram = useSlitSpectra(models, mode);
  return (
    <>
      <BoardBar>
        <ContoursTool state={state} onState={onState} hasErrors={hasErrors} />
      </BoardBar>
      <BoardBody rolls caption={captionOf(models, several, state.contours ? { hasErrors } : null)}>
        {(room) => (
          <CutBlocks
            {...props}
            items={items}
            cuts={[{ key: 'slit', title: 'Along the slit', step: first.model.step[0] }]}
            diagrams={[diagram]}
            mode={mode}
            room={room}
          />
        )}
      </BoardBody>
    </>
  );
}
