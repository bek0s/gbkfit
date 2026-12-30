import { IconButton } from '../button/IconButton';
import { FoldAllSign, UnfoldAllSign } from '../icons/signs';

// What unfolds every part of a section (what: their kind, e.g. 'piece'), or,
// once they all are, folds them; none of a section of no parts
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
