// What takes a click itself: the controls, and what marks itself with
// data-own-click, e.g. a text to be selected
const OWN_CLICK = 'input, button, textarea, [role="slider"], [data-own-click]';

// Whether a click in something that a click opens, e.g. a row, is of
// something in it that takes it itself
export function isOwnClick({ target }: { target: EventTarget }): boolean {
  return target instanceof Element && target.closest(OWN_CLICK) !== null;
}
