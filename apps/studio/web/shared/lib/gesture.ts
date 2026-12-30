// The number of the user's current gesture. The number goes up when the pointer is pressed, when
// something is clicked (also by a key), and when a field takes the focus. By this number the edits
// of one gesture, e.g. of a slider that is being dragged, are told from the edits of the next
// gesture.
let gesture = 0;
// While the pointer is pressed, a field that takes the focus does not start a new gesture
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
