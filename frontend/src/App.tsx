import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router';
import { AppShell } from '@/components/layout/AppShell';
import { StudioProvider } from '@/context/StudioContext';

const LandingPage = lazy(() =>
  import('@/pages/LandingPage').then((m) => ({ default: m.LandingPage })),
);
const OverviewPage = lazy(() =>
  import('@/pages/OverviewPage').then((m) => ({ default: m.OverviewPage })),
);
const HubPage = lazy(() => import('@/pages/HubPage').then((m) => ({ default: m.HubPage })));
const ModelsPage = lazy(() =>
  import('@/pages/ModelsPage').then((m) => ({ default: m.ModelsPage })),
);
const PipelinePage = lazy(() =>
  import('@/pages/PipelinePage').then((m) => ({ default: m.PipelinePage })),
);
const VisionPage = lazy(() =>
  import('@/pages/VisionPage').then((m) => ({ default: m.VisionPage })),
);
const BenchmarksPage = lazy(() =>
  import('@/pages/BenchmarksPage').then((m) => ({ default: m.BenchmarksPage })),
);
const ActivityPage = lazy(() =>
  import('@/pages/ActivityPage').then((m) => ({ default: m.ActivityPage })),
);
const OpsPage = lazy(() =>
  import('@/pages/OpsPage').then((m) => ({ default: m.OpsPage })),
);

function RouteFallback() {
  return (
    <div className="flex min-h-[40vh] items-center justify-center text-sm opacity-70">
      Loading view…
    </div>
  );
}

function ConsoleRoutes() {
  return (
    <AppShell>
      <Suspense fallback={<RouteFallback />}>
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
          <Route path="/ops" element={<OpsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </AppShell>
  );
}

export function App() {
  return (
    <StudioProvider>
      <BrowserRouter>
        <Suspense fallback={<RouteFallback />}>
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/*" element={<ConsoleRoutes />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </StudioProvider>
  );
}
