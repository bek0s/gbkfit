// Prepares the page for a figure of a view: the light scheme on white, with the elements that only
// a figure shows (data-export="only"), e.g. a caption.
import { flushSync } from 'react-dom';
import { SCHEME_MARK } from '@/shared/design/tokens';

const STYLE =
  '* { transition: none !important; } [data-export="only"] { display: block !important; }';

// Call `make` while the page is prepared, and return its result. The user does not see the change,
// because the page is put back before the next frame is drawn. The observer only waits until the
// code that follows the scheme has been told of the change. flushSync then draws the changes of
// React at once.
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
