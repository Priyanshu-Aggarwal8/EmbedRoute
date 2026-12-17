import { BrowserRouter, Navigate, Route, Routes } from 'react-router';
import { AppShell } from '@/components/layout/AppShell';
import { StudioProvider } from '@/context/StudioContext';
import { ActivityPage } from '@/pages/ActivityPage';
import { BenchmarksPage } from '@/pages/BenchmarksPage';
import { HubPage } from '@/pages/HubPage';
import { LandingPage } from '@/pages/LandingPage';
import { ModelsPage } from '@/pages/ModelsPage';
import { OverviewPage } from '@/pages/OverviewPage';
import { PlaygroundPage } from '@/pages/PlaygroundPage';
import { RouterPage } from '@/pages/RouterPage';
import { VisionPage } from '@/pages/VisionPage';

function ConsoleRoutes() {
  return (
    <AppShell>
      <Routes>
        <Route path="/dashboard" element={<OverviewPage />} />
        <Route path="/hub" element={<HubPage />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="/playground/*" element={<PlaygroundPage />} />
        <Route path="/router" element={<RouterPage />} />
        <Route path="/vision" element={<VisionPage />} />
        <Route path="/benchmarks" element={<BenchmarksPage />} />
        <Route path="/activity" element={<ActivityPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AppShell>
  );
}

export function App() {
  return (
    <StudioProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/*" element={<ConsoleRoutes />} />
        </Routes>
      </BrowserRouter>
    </StudioProvider>
  );
}
