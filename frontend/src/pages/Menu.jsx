import { useNavigate } from 'react-router-dom';
import detectionImg from '../assets/detection.png';
import logoImg from '../assets/logo.png';
import './Menu.css';

const menuItems = [
  {
    key: 'upload',
    icon: '📁',
    title: 'Upload Video',
    description: 'Upload a pre-recorded game or training clip for deep learning analysis.',
    badge: 'Ready',
    badgeType: 'ready',
    path: '/upload',
  },
  {
    key: 'shot',
    icon: '🏀',
    title: 'Shot Feedback',
    description: 'Upload a shot clip and get AI coaching — arc angle, trajectory overlay, and make/miss prediction.',
    badge: 'Ready',
    badgeType: 'ready',
    path: '/shot',
  },
  {
    key: 'live',
    icon: '📷',
    title: 'Live View',
    description: 'Stream your webcam or connected camera for real-time player and ball tracking.',
    badge: 'Coming soon',
    badgeType: 'soon',
    path: '/live',
  },
  {
    key: 'dashboard',
    icon: '📊',
    title: 'Dashboard',
    description: 'View aggregated stats, court heatmaps and session breakdowns from analysed videos.',
    badge: 'Ready',
    badgeType: 'ready',
    path: '/dashboard',
  },
  {
    key: 'replay',
    icon: '▶',
    title: 'Replay',
    description: 'Scrub through processed footage with bounding box overlays and frame-by-frame control.',
    badge: 'Coming soon',
    badgeType: 'soon',
    path: '/replay',
  },
  {
    key: 'sessions',
    icon: '📂',
    title: 'Sessions',
    description: 'Browse, reload and compare all past uploaded video sessions and their results.',
    badge: 'Coming soon',
    badgeType: 'soon',
    path: '/sessions',
  },
  {
    key: 'settings',
    icon: '⚙',
    title: 'Settings',
    description: 'Configure model confidence threshold, max workers and accepted file formats.',
    badge: 'Coming soon',
    badgeType: 'soon',
    path: '/settings',
  },
];



export default function Menu() {
  const navigate = useNavigate();

  return (
    <div className="menu-page">
      {/* Hero */}
      <section className="menu-hero">
        <div className="menu-hero-row">
          <div className="menu-detection-left">
            <img src={detectionImg} alt="Detection preview left" className="menu-detection-img" />
          </div>
          <img src={logoImg} alt="Hooper Vision" className="menu-logo" />
          <div className="menu-detection-right">
            <img src={detectionImg} alt="Detection preview right" className="menu-detection-img" />
          </div>
        </div>
        <p className="menu-tagline">
          <span className="menu-tagline-accent">AI-powered</span> basketball officiating and analytics.
          <br />
          Upload a game, go live, or explore your stats.
        </p>
        <div className="menu-divider" />
      </section>

      {/* Cards */}
      <div className="menu-grid">
        {menuItems.map((item) => (
          <div
            key={item.key}
            className="menu-card"
            onClick={() => navigate(item.path)}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => e.key === 'Enter' && navigate(item.path)}
          >
            <div className="menu-card-icon">{item.icon}</div>
            <h3 className="menu-card-title">{item.title}</h3>
            <p className="menu-card-desc">{item.description}</p>
            <span className={`menu-badge ${item.badgeType === 'ready' ? 'menu-badge-ready' : 'menu-badge-soon'}`}>
              {item.badge}
            </span>
          </div>
        ))}
      </div>

      {/* Footer */}

    </div>
  );
}
