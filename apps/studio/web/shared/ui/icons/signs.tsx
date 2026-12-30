// The small signs of the controls, drawn as lines in the colour of the text. They are finer than
// the icons.
import type { ReactNode } from 'react';
import styles from './icons.module.css';

const Sign = ({ children }: { children: ReactNode }) => (
  <svg className={styles.sign} viewBox="0 0 16 16" aria-hidden="true">
    {children}
  </svg>
);

const sign = (path: string) =>
  function PathSign() {
    return (
      <Sign>
        <path d={path} />
      </Sign>
    );
  };

// Steps to the previous and to the next item
export const BeforeSign = sign('M10 4L6 8l4 4');
export const AfterSign = sign('M6 4l4 4-4 4');

export const MinusSign = sign('M4.5 8h7');
export const PlusSign = sign('M4.5 8h7M8 4.5v7');
export const RemoveSign = sign('M4.5 4.5l7 7M11.5 4.5l-7 7');

export const UnfoldAllSign = sign('M4 6l4-4 4 4M4 10l4 4 4-4');
export const FoldAllSign = sign('M4 2l4 4 4-4M4 14l4-4 4 4');

// Enlarge a view to the size of all views, and back
export const MaximizeSign = sign('M9.5 6.5l4-4M10 2.5h3.5V6M6.5 9.5l-4 4M2.5 10v3.5H6');
export const RestoreSign = sign('M13.5 2.5L9.5 6.5M9.5 3v3.5H13M2.5 13.5l4-4M3 9.5h3.5V13');

// A panel at one side of a screen
export const PanelSign = ({ side }: { side: 'left' | 'right' }) => (
  <Sign>
    <path d={`M2.5 3h11v10h-11zM${side === 'left' ? 6.5 : 9.5} 3v10`} />
  </Sign>
);

// A menu with the actions for something
export const DotsSign = () => (
  <Sign>
    <circle cx="3.5" cy="8" r=".9" />
    <circle cx="8" cy="8" r=".9" />
    <circle cx="12.5" cy="8" r=".9" />
  </Sign>
);

// Whether a part is shown in a picture or hidden
export const ShownSign = () => (
  <Sign>
    <path d="M1.5 8s2.5-4.5 6.5-4.5 6.5 4.5 6.5 4.5-2.5 4.5-6.5 4.5S1.5 8 1.5 8z" />
    <circle cx="8" cy="8" r="1.8" />
  </Sign>
);
export const HiddenSign = () => (
  <Sign>
    <path d="M2 2l12 12" />
    <path d="M6.2 4c.6-.3 1.2-.5 1.8-.5 4 0 6.5 4.5 6.5 4.5s-.7 1.3-2 2.5M4 5.6C2.4 6.8 1.5 8 1.5 8s2.5 4.5 6.5 4.5c.9 0 1.8-.2 2.6-.6" />
  </Sign>
);

// Whether two values are kept equal or can differ: the links of a chain
export const LinkedSign = () => (
  <Sign>
    <path d="M6.6 9.4l2.8-2.8" />
    <path d="M7.3 4.6l1.1-1.1a2.7 2.7 0 013.8 3.8l-1.1 1.1" />
    <path d="M8.7 11.4l-1.1 1.1a2.7 2.7 0 01-3.8-3.8l1.1-1.1" />
  </Sign>
);
export const UnlinkedSign = () => (
  <Sign>
    <path d="M7.3 4.6l1.1-1.1a2.7 2.7 0 013.8 3.8l-1.1 1.1" />
    <path d="M8.7 11.4l-1.1 1.1a2.7 2.7 0 01-3.8-3.8l1.1-1.1" />
    <path d="M5.2 2.6v1.6M2.6 5.2h1.6M10.8 13.4v-1.6M13.4 10.8h-1.6" />
  </Sign>
);

// The sign of something that unfolds. It points down when open.
export const Chevron = ({ open = false, className }: { open?: boolean; className?: string }) => (
  <svg
    className={[styles.chevron, className].filter(Boolean).join(' ')}
    data-open={open || undefined}
    viewBox="0 0 16 16"
    aria-hidden="true"
  >
    <path d="M6 4l4 4-4 4" />
  </svg>
);

// The sign of a button that opens a menu
export const Caret = () => (
  <svg className={styles.caret} data-export="skip" viewBox="0 0 12 12" aria-hidden="true">
    <path d="M2.5 4.3L6 7.8l3.5-3.5" />
  </svg>
);
