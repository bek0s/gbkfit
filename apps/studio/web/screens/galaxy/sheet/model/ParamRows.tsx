import type { Param } from '@/entities/parameter/params';
import { ParamLine } from '../ParamLine';
import { useFolds } from './folds';

// Parameters of the model, a row each
export function ParamRows({
  params,
  limit,
}: {
  params: Param[];
  // The most that their lengths reach, e.g. those of the height of a trait
  limit?: number;
}) {
  const { values, toggleValues } = useFolds();
  return params.map((param) => (
    <ParamLine
      key={param.name}
      param={param}
      limit={limit}
      open={values === param.name}
      onOpen={() => toggleValues(param.name)}
    />
  ));
}
