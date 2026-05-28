import { NavLink } from 'react-router-dom'
import logoImg from '../assets/logo.png'
import './Navbar.css'

const links = [
  { to: '/upload',    label: 'Upload',    icon: '📤' },
  { to: '/live',      label: 'Live View', icon: '📷' },
  { to: '/replay',    label: 'Replay',    icon: '▶️' },
  { to: '/dashboard', label: 'Dashboard', icon: '📊' },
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
              <span className="nav-label">{label}</span>
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  )
}
