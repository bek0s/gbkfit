import type { Param } from '@/entities/parameter/param';
import { ParamLine } from '../ParamLine';
import { useFolds } from './folds';

// A row for each of some parameters
export function ParamRows({
  params,
  limit,
}: {
  params: Param[];
  // The largest length that their sliders reach, e.g. the zmax of the height of a trait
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
