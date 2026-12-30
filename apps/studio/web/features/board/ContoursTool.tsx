// The switch of the contours of the models, which are drawn over every picture
import { upperFirst } from '@mantine/hooks';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { levelsText } from './contours';
import type { ViewProps } from './state';

// hasErrors: Whether the data have errors. If they do, the levels of the contours are in σ.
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
