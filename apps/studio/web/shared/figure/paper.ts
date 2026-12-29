// The page as it is for paper, while a figure is made of a view of it: in the
// light scheme, whatever the page is in, on white, with what is only for a
// figure (marked data-export="only", e.g. its caption).
import { flushSync } from 'react-dom';
import { SCHEME_MARK } from '@/shared/design/tokens';

const STYLE =
  '* { transition: none !important; } [data-export="only"] { display: block !important; }';

// What is made of a view while the page is so. The page is as it was again
// before the next frame, so that none of it is seen: nothing here waits for
// more than the end of what runs. A mutation is told then, first to what
// follows the scheme, whose changes are drawn at once.
export async function onPaper<T>(view: HTMLElement, make: () => T): Promise<T> {
  const root = document.documentElement;
  const scheme = root.getAttribute(SCHEME_MARK) ?? 'dark';
  const paper = document.createElement('style');
  paper.textContent = STYLE;
  document.head.append(paper);
  view.style.setProperty('--bg', '#fff');
  try {
    await new Promise<void>((resolve) => {
      const observer = new MutationObserver(() => {
        observer.disconnect();
        flushSync(() => {});
        resolve();
      });
      observer.observe(root, { attributes: true, attributeFilter: [SCHEME_MARK] });
      root.setAttribute(SCHEME_MARK, 'light');
    });
    return make();
  } finally {
    root.setAttribute(SCHEME_MARK, scheme);
    view.style.removeProperty('--bg');
    paper.remove();
  }
}
