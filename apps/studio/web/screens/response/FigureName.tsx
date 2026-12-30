import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { BeforeError, FigureTitle, Remark } from '@/shared/ui/view/FigureTitle';
import { SCALES, type ResponseScale } from './scale';

// The title of the figure of a response, with the name of the values beside it. If the chosen
// pixels or channels cannot be used, the problem is shown in place of the name of the values. The
// same is done for an error that keeps an older drawing on the screen.
export const FigureName = ({
  title,
  scale,
  problem,
  error,
}: {
  title: string;
  scale: ResponseScale;
  problem: string | null;
  error: string | null;
}) => (
  <FigureTitle
    title={title}
    about={
      problem !== null ? (
        <Remark tone="warn" more={problem}>
          {problem}
        </Remark>
      ) : error !== null ? (
        <BeforeError why={error} />
      ) : (
        SCALES[scale].values
      )
    }
  />
);

// Shown in place of a figure that cannot be drawn: the error, or another text
export const Undrawn = ({ error, text }: { error: string | null; text?: string | null }) => (
  <Empty>{error ? <Failure>{error}</Failure> : (text ?? 'Drawing…')}</Empty>
);
