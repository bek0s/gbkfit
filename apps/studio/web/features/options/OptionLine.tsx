// The row of one option: its title, description and unit, and the control that sets it. The
// problems of the option are shown here.
import type { ReactNode } from 'react';
import { Row, RowGroup, RowLabel } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import type { Option } from './option';

export const OptionLine = ({
  option,
  unit = option.unit,
  control,
  children,
}: {
  option: Option;
  unit?: ReactNode;
  control: ReactNode;
  // Shown under the row, e.g. the options of the chosen value
  children?: ReactNode;
}) => (
  <ProblemField path={option.path} label={option.problemLabel}>
    <Row
      label={option.title}
      about={option.about}
      unit={unit}
      note={option.note}
      control={control}
    />
    {children}
  </ProblemField>
);

// A group of rows under a title, for an option that holds other options
export const OptionGroup = ({ option, children }: { option: Option; children: ReactNode }) => (
  <ProblemField path={option.path} label={option.problemLabel}>
    <RowLabel label={option.title} about={option.about} note={option.note} />
    <RowGroup>{children}</RowGroup>
  </ProblemField>
);
