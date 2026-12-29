// The row of an option: its title, what it is and its unit, and the control that
// sets it; the home of its problems.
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
  // What is under its row, e.g. the options of its value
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

// One that is a group of rows, under its title
export const OptionGroup = ({ option, children }: { option: Option; children: ReactNode }) => (
  <ProblemField path={option.path} label={option.problemLabel}>
    <RowLabel label={option.title} about={option.about} note={option.note} />
    <RowGroup>{children}</RowGroup>
  </ProblemField>
);
