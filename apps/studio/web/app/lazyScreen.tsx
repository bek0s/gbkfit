// A screen whose code is read apart from the page: as it is first shown, or
// before, while the page is idle (see preloadScreens in screens.tsx). One
// read before is shown at once, with no moment without it.
import { lazy, useState, type ComponentType } from 'react';

export type LazyScreen<Props> = ComponentType<Props> & { preload: () => Promise<unknown> };

export function lazyScreen<Props extends object>(
  read: () => Promise<ComponentType<Props>>,
): LazyScreen<Props> {
  let Ready: ComponentType<Props> | null = null;
  const preload = async () => {
    Ready ??= await read();
    return { default: Ready };
  };
  const Reading = lazy(preload);
  function Screen(props: Props) {
    // (the same one while it is shown, also as it gets ready)
    const [Shown] = useState<ComponentType<Props>>(() => Ready ?? Reading);
    return <Shown {...props} />;
  }
  return Object.assign(Screen, { preload });
}
