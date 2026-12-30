import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { BeforeError, FigureTitle, Remark } from '@/shared/ui/view/FigureTitle';
import { SCALES, type ResponseScale } from './scale';

// The name of the figure of a response, and what its values are; or, in place of
// that, what is wrong with what it is drawn on, or why it is still the last drawing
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

// In the place of a figure that is not drawn: why
export const Undrawn = ({ error, text }: { error: string | null; text?: string | null }) => (
  <Empty>{error ? <Failure>{error}</Failure> : (text ?? 'Drawing…')}</Empty>
);
