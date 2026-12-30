import { Tooltip } from '@mantine/core';
import type { ReactElement } from 'react';
import styles from './ProblemTip.module.css';

// Shows the problems of an element while the pointer is on it or while it has the focus. `text` is
// null if there are no problems. `opened` shows the text in any case.
export function ProblemTip({
  text,
  opened,
  position = 'top-start',
  children,
}: {
  text: string | null;
  opened?: boolean;
  position?: 'top' | 'top-start';
  children: ReactElement;
}) {
  return (
    <Tooltip
      label={text}
      disabled={text === null}
      opened={opened}
      multiline
      maw={360}
      position={position}
      openDelay={120}
      classNames={{ tooltip: styles.tip }}
      events={{ hover: true, focus: true, touch: true }}
    >
      {children}
    </Tooltip>
  );
}
