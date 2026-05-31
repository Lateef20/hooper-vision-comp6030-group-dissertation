import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import logoImg from '../assets/logo.png'
import './Navbar.css'

const links = [
  { to: '/upload',    label: 'Upload',        icon: '📤' },
  { to: '/shot',      label: 'Shot Feedback', icon: '🏀' },
  { to: '/replay',    label: 'Replay',        icon: '▶️' },
  { to: '/logs',      label: 'Logs',          icon: '🖥️' },
]

export default function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false)

  return (
    <nav className="navbar">
      <NavLink to="/" className="navbar-brand" onClick={() => setMenuOpen(false)}>
        <img src={logoImg} alt="Hooper Vision" className="navbar-logo-img" />
      </NavLink>

      <button
        className="navbar-hamburger"
        onClick={() => setMenuOpen(o => !o)}
        aria-label="Toggle navigation"
        aria-expanded={menuOpen}
      >
        <span className={`hamburger-bar${menuOpen ? ' open' : ''}`} />
        <span className={`hamburger-bar${menuOpen ? ' open' : ''}`} />
        <span className={`hamburger-bar${menuOpen ? ' open' : ''}`} />
      </button>

      <ul className={`navbar-links${menuOpen ? ' open' : ''}`}>
        {links.map(({ to, label, icon }) => (
          <li key={to}>
            <NavLink
              to={to}
              className={({ isActive }) =>
                'nav-link' + (isActive ? ' nav-link-active' : '')
              }
              onClick={() => setMenuOpen(false)}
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
