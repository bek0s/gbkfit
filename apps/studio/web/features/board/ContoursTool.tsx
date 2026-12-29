// Whether the contours of the models are on every picture
import { upperFirst } from '@mantine/hooks';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { levelsText } from './contours';
import type { ViewProps } from './state';

// hasErrors: whether the data have errors, which the levels are then of
export function ContoursTool({
  state,
  onState,
  hasErrors,
}: Pick<ViewProps, 'state' | 'onState'> & { hasErrors: boolean }) {
  return (
    <span title={upperFirst(levelsText(hasErrors))}>
      <Checkbox
        label="Model contours"
        checked={state.contours}
        onChange={(contours) => onState({ contours })}
      />
    </span>
  );
}
