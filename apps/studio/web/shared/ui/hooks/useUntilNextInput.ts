import { useEffect, useState } from 'react';

// A value that lasts until the next click or key anywhere on the page, e.g. a message. It is null
// when there is none.
export function useUntilNextInput<T>(): [T | null, (value: T | null) => void] {
  const [value, setValue] = useState<T | null>(null);
  useEffect(() => {
    if (value === null) return;
    const end = () => setValue(null);
    document.addEventListener('pointerdown', end, true);
    document.addEventListener('keydown', end, true);
    return () => {
      document.removeEventListener('pointerdown', end, true);
      document.removeEventListener('keydown', end, true);
    };
  }, [value]);
  return [value, setValue];
}
