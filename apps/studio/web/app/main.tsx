// The page of the Studio: its look (the components of Mantine in the
// theme chosen, its fonts and colours, see theme.ts, in the scheme of the
// system unless another is chosen), the cache of the answers of the server
// (refreshed by its events, see app/stream.ts), and the Studio;
// started once the preferences of the user (see api/preferences.ts) and
// the folder that the server serves (see api/workspace.ts) are read, so
// that it starts in them.
import '@/shared/design/layers.css';
import { MantineProvider } from '@mantine/core';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { StrictMode, useMemo, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { pageLocationNow, startPageLocation } from '@/entities/location/pageLocation';
import { startRenewal } from '@/entities/renewal/renew';
import { takeToken } from '@/shared/api/client';
import { App } from './App';
import { loadPreferences } from '@/shared/api/preferences';
import { loadWorkspace } from '@/shared/api/workspace';
import { preloadScreens, readAhead } from './screens';
import { mantineTheme, resolver, schemeManager, useTheme } from '@/shared/design/theme';

takeToken();

// (networkMode: what the browser says of the network does not matter to a
// server that can be on this computer: a request is sent, and fails if it
// is out of reach, rather than wait)
const client = new QueryClient({
  defaultOptions: {
    queries: { staleTime: Infinity, retry: 1, networkMode: 'always' },
    mutations: { networkMode: 'always' },
  },
});

startRenewal(client);

// (Mantine, in the theme chosen, drawn again as another is)
function Themed({ children }: { children: ReactNode }) {
  const chosen = useTheme();
  const [theme, variables] = useMemo(() => [mantineTheme(chosen), resolver(chosen)], [chosen]);
  return (
    <MantineProvider
      theme={theme}
      cssVariablesResolver={variables}
      colorSchemeManager={schemeManager}
      defaultColorScheme="auto"
    >
      {children}
    </MantineProvider>
  );
}

void Promise.all([loadPreferences(), loadWorkspace()]).then(() => {
  startPageLocation();
  const { project, screen } = pageLocationNow();
  if (project !== null) readAhead(client, project, screen);
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <Themed>
        <QueryClientProvider client={client}>
          <App />
        </QueryClientProvider>
      </Themed>
    </StrictMode>,
  );
  preloadScreens();
});
