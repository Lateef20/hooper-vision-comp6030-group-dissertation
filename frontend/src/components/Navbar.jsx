import { NavLink } from 'react-router-dom'
import './Navbar.css'

const links = [
  { to: '/upload',    label: 'Upload',    icon: '📤' },
  { to: '/live',      label: 'Live View', icon: '📷' },
  { to: '/dashboard', label: 'Dashboard', icon: '📊' },
]

export default function Navbar() {
  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <span className="navbar-logo">🏀</span>
        <span className="navbar-title">Hooper Vision</span>
      </div>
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
