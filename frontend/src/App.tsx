import React from "react";
import { AppShell } from "./components/AppShell";
import { StandaloneCameraPage } from "./pages/StandaloneCameraPage";

export function App() {
  return (
    <AppShell>
      <StandaloneCameraPage />
    </AppShell>
  );
}

export default App;
