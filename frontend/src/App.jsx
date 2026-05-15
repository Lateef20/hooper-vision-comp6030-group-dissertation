import { Route, Routes } from 'react-router-dom'
import Navbar from './components/Navbar'
import Dashboard from './pages/Dashboard'
import LiveView from './pages/LiveView'
import Logs from './pages/Logs'
import Menu from './pages/Menu'
import Replay from './pages/Replay'
import ShotFeedback from './pages/ShotFeedback'
import Upload from './pages/Upload'

export default function App() {
  return (
    <div className="app">
      <Navbar />
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Menu />} />
          <Route path="/upload" element={<Upload />} />
          <Route path="/shot" element={<ShotFeedback />} />
          <Route path="/live" element={<LiveView />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/replay" element={<Replay />} />
          <Route path="/logs" element={<Logs />} />
        </Routes>
      </main>
    </div>
  )
}
