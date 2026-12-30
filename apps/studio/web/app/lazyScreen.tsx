// A screen whose code is loaded apart from the page. It is loaded when the screen is first shown,
// or before that, while the page is idle (see preloadScreens in screens.tsx). If the code is
// already there, the screen shows at once.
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
    // The component must not change while it is shown, also when its code arrives
    const [Shown] = useState<ComponentType<Props>>(() => Ready ?? Reading);
    return <Shown {...props} />;
  }
  return Object.assign(Screen, { preload });
}
