// The start of the page of the Studio. It sets the look, i.e. the components of Mantine in the
// chosen theme with its fonts and colours (see theme.ts), and the cache of the answers of the
// server, which the events of the server keep up to date (see stream.ts).
//
// The page starts once the preferences of the user (see api/preferences.ts) and the folder that the
// server serves (see api/workspace.ts) are read, so that it has them from the first moment.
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

// networkMode: The server can run on this computer, so it does not matter whether the browser is
// online. A request is always sent, and fails if the server cannot be reached. By default it would
// wait for the network.
const client = new QueryClient({
  defaultOptions: {
    queries: { staleTime: Infinity, retry: 1, networkMode: 'always' },
    mutations: { networkMode: 'always' },
  },
});

startRenewal(client);

// Mantine in the chosen theme. A change of the theme draws the page again.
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
