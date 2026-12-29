import { HiddenSign, ShownSign } from '../icons/signs';
import { IconButton } from './IconButton';

// The eye of a piece: it hides the piece in the picture, or shows it again
export function EyeButton({
  what,
  isHidden,
  onClick,
}: {
  what: string;
  isHidden: boolean;
  onClick: () => void;
}) {
  return (
    <IconButton
      size="row"
      title={isHidden ? 'Show in the picture' : 'Hide in the picture (not saved)'}
      label={`${isHidden ? 'Show' : 'Hide'} ${what} in the picture`}
      onClick={(event) => {
        event.stopPropagation();
        onClick();
      }}
    >
      {isHidden ? <HiddenSign /> : <ShownSign />}
    </IconButton>
  );
}
