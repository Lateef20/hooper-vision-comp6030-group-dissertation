import { Routes, Route, Navigate } from 'react-router-dom'
import Navbar from './components/Navbar'
import Upload from './pages/Upload'
import LiveView from './pages/LiveView'
import Dashboard from './pages/Dashboard'

export default function App() {
  return (
    <div className="app">
      <Navbar />
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Navigate to="/upload" replace />} />
          <Route path="/upload" element={<Upload />} />
          <Route path="/live" element={<LiveView />} />
          <Route path="/dashboard" element={<Dashboard />} />
        </Routes>
      </main>
    </div>
  )
}
