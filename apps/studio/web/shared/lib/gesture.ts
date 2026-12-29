// The gesture that the user makes, by its number: another as the pointer is
// pressed, as something is clicked (also by a key), and as a field takes the
// focus. So the edits of one (a slider dragged, a number typed) are told from
// those of the next.
let gesture = 0;
// (the focus that a press takes is part of it)
let isPressed = false;

const listen = (type: string, listener: () => void) =>
  window.addEventListener(type, listener, { capture: true });

listen('pointerdown', () => {
  isPressed = true;
  gesture += 1;
});
listen('pointerup', () => (isPressed = false));
listen('pointercancel', () => (isPressed = false));
listen('click', () => (gesture += 1));
listen('focusin', () => {
  if (!isPressed) gesture += 1;
});

export const gestureNow = (): number => gesture;
