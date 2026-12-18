import { BrowserRouter, Navigate, Route, Routes } from 'react-router';
import { AppShell } from '@/components/layout/AppShell';
import { StudioProvider } from '@/context/StudioContext';
import { ActivityPage } from '@/pages/ActivityPage';
import { BenchmarksPage } from '@/pages/BenchmarksPage';
import { HubPage } from '@/pages/HubPage';
import { LandingPage } from '@/pages/LandingPage';
import { ModelsPage } from '@/pages/ModelsPage';
import { OverviewPage } from '@/pages/OverviewPage';
import { PipelinePage } from '@/pages/PipelinePage';
import { VisionPage } from '@/pages/VisionPage';

function ConsoleRoutes() {
  return (
    <AppShell>
      <Routes>
        <Route path="/dashboard" element={<OverviewPage />} />
        <Route path="/hub" element={<HubPage />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="/pipeline" element={<PipelinePage />} />
        <Route path="/playground/*" element={<Navigate to="/pipeline" replace />} />
        <Route path="/router" element={<Navigate to="/pipeline" replace />} />
        <Route path="/vision" element={<VisionPage />} />
        <Route path="/benchmarks" element={<BenchmarksPage />} />
        <Route path="/benchmark-lab" element={<Navigate to="/benchmarks" replace />} />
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
