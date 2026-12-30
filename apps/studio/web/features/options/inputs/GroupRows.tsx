import { isObject } from '@/shared/lib/options';
import { RowGroup } from '@/shared/ui/sheet/Row';
import type { HasRows, InputProps } from '../option';
import { OptionGroup, OptionLine } from '../OptionLine';
import { ListItemRows, RemoveItem } from './ListItemRows';

// The rows of an option that is an object, e.g. a depth axis, under its title
export const GroupRows = ({
  option,
  reading: { node },
  value,
  onChange,
  Rows,
}: InputProps<'group'> & HasRows) => (
  <OptionGroup option={option}>
    <Rows
      node={node}
      value={isObject(value) ? value : {}}
      path={option.path}
      onChange={(next) => onChange(Object.keys(next).length ? next : undefined)}
    />
  </OptionGroup>
);

// The rows of a list of such objects, e.g. the exposures of a slitless spectrograph
export const GroupsRows = ({
  reading: { node },
  Rows,
  ...list
}: InputProps<'groups'> & HasRows) => (
  <ListItemRows {...list} start={() => ({})}>
    {({ option, value, onChange, onRemove }) => (
      <OptionLine
        option={option}
        control={<RemoveItem label={option.problemLabel} onClick={onRemove} />}
      >
        <RowGroup>
          <Rows node={node} value={value} path={option.path} onChange={onChange} />
        </RowGroup>
      </OptionLine>
    )}
  </ListItemRows>
);
