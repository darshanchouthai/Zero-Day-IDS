export const Header = ({ status }) => {
  return (
    <header className="hero">
      <div>
        <p className="eyebrow">Zero-Day IDS Dashboard</p>
        <h1>Realtime intrusion detection with alerts and domain monitoring</h1>
        <p className="hero-copy">
          Monitor selected domains, upload simulated traffic, and inspect detection analytics with modern graphs and live alerts.
        </p>
      </div>
      <div className="hero-stat-card">
        <span>Backend</span>
        <strong>{status ? (status.loaded ? 'Online' : 'Offline') : 'Loading...'}</strong>
        <p>{status?.loaded ? 'Models loaded successfully.' : 'Start the Flask API before using the dashboard.'}</p>
      </div>
    </header>
  )
}
