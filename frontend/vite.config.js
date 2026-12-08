import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The Vite 8/Rolldown minifier can fail on constrained Windows machines.
// This dashboard is small, so favor a dependable production build over a
// marginally smaller bundle.
export default defineConfig({
  plugins: [react()],
  build: { minify: false },
})
