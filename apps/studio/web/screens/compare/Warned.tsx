// What is wrong with a result of a comparison, beside its name wherever it
// is called the best: the worst of it in a few words, all of it on hover
// (nothing of a result without warnings)
import { warnedText, type FitWarning } from '../fit/result';

export function Warned({ warnings }: { warnings: FitWarning[] }) {
  const text = warnedText(warnings);
  return (
    text && (
      <span className="fx-cp-flag" title={warnings.map(({ message }) => message).join('\n')}>
        ▲ {text}
      </span>
    )
  );
}
