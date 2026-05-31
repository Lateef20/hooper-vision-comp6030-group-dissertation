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
    path: '/upload',
  },
  {
    key: 'shot',
    icon: '🏀',
    title: 'Shot Feedback',
    description: 'Upload a shot clip and get AI coaching — arc angle, trajectory overlay, and make/miss prediction.',
    path: '/shot',
  },
  {
    key: 'replay',
    icon: '▶',
    title: 'Replay',
    description: 'Scrub through processed footage with bounding box overlays and frame-by-frame control.',
    path: '/replay',
  },
  {
    key: 'logs',
    icon: '🖥️',
    title: 'Logs',
    description: 'View real-time processing logs and debug output from the backend pipeline.',
    path: '/logs',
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
          </div>
        ))}
      </div>

      {/* Footer */}

    </div>
  );
}
