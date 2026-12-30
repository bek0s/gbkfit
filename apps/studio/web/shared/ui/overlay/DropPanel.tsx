import { Popover, type PopoverProps } from '@mantine/core';
import { cloneElement, useState, type ReactElement, type ReactNode } from 'react';
import { useEscape } from '../hooks/keys';

// A panel that opens from a button and can hold more than a menu, e.g. a list with buttons. Escape
// or a click elsewhere closes it. The children are a function that is given the function to close
// the panel.
export function DropPanel({
  label,
  target,
  position,
  width,
  className,
  children,
}: {
  label: string;
  target: ReactElement<{ onClick?: () => void }>;
  position: PopoverProps['position'];
  width: number;
  className: string;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const close = () => setOpen(false);
  useEscape(open ? close : null);
  return (
    <Popover
      opened={open}
      onChange={setOpen}
      position={position}
      offset={5}
      width={width}
      // A field in the panel may need Escape for itself
      closeOnEscape={false}
    >
      <Popover.Target>{cloneElement(target, { onClick: () => setOpen(!open) })}</Popover.Target>
      <Popover.Dropdown className={className} aria-label={label}>
        {children(close)}
      </Popover.Dropdown>
    </Popover>
  );
}
