import { Tooltip } from '@mantine/core';
import type { ReactElement } from 'react';
import styles from './ProblemTip.module.css';

// What is wrong with a thing of the page, by it on hover or as it is
// focused (null: nothing; opened: shown whether or not it is pointed at)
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
