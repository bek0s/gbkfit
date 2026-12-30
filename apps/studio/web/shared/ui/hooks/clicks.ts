// The elements that handle a click themselves: controls, and elements with the attribute
// data-own-click, e.g. a text that can be selected
const OWN_CLICK = 'input, button, textarea, [role="slider"], [data-own-click]';

// Whether a click was on a control inside an element and not on the element itself. A row that
// opens on a click uses this to ignore a click on its box.
export function isOwnClick({ target }: { target: EventTarget }): boolean {
  return target instanceof Element && target.closest(OWN_CLICK) !== null;
}
