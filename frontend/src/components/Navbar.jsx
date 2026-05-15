import { NavLink } from 'react-router-dom'
import logoImg from '../assets/logo.png'
import './Navbar.css'

const links = [
  { to: '/upload',    label: 'Upload',        icon: '📤' },
  { to: '/shot',      label: 'Shot Feedback', icon: '🏀' },
  { to: '/replay',    label: 'Replay',        icon: '▶️' },
  { to: '/dashboard', label: 'Dashboard',     icon: '📊' },
  { to: '/logs',      label: 'Logs',          icon: '🖥️' },
]

export default function Navbar() {
  return (
    <nav className="navbar">
      <NavLink to="/" className="navbar-brand">
        <img src={logoImg} alt="Hooper Vision" className="navbar-logo-img" />
      </NavLink>
      <ul className="navbar-links">
        {links.map(({ to, label, icon }) => (
          <li key={to}>
            <NavLink
              to={to}
              className={({ isActive }) =>
                'nav-link' + (isActive ? ' nav-link-active' : '')
              }
            >
              <span className="nav-icon">{icon}</span>
              {label}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  )
}
