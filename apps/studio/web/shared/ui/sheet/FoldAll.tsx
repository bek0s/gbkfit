import { IconButton } from '../button/IconButton';
import { FoldAllSign, UnfoldAllSign } from '../icons/signs';

// The button that unfolds all parts of a section, or folds them if all are unfolded. `what` names
// the parts, e.g. 'component'. There is no button for a section without parts.
export function FoldAll({
  what,
  canUnfold,
  canFold,
  onUnfold,
  onFold,
}: {
  what: string;
  canUnfold: boolean;
  canFold: boolean;
  onUnfold: () => void;
  onFold: () => void;
}) {
  if (!canUnfold && !canFold) return null;
  const title = `${canUnfold ? 'Unfold' : 'Fold'} every ${what}`;
  return (
    <IconButton size="row" label={title} onClick={canUnfold ? onUnfold : onFold}>
      {canUnfold ? <UnfoldAllSign /> : <FoldAllSign />}
    </IconButton>
  );
}
