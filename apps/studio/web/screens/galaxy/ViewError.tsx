// Why a view of a galaxy cannot be drawn: in its middle, or, over its last
// picture, at the foot of it.
import { problemText } from '../../components/Problems';

export function ViewError({ message, over }: { message: string; over?: boolean }) {
  return (
    <p className="gx-error" data-over={over || undefined}>
      {problemText(message)}
    </p>
  );
}
