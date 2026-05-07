const TAB_KEYS = ['dashboard', 'single', 'batch', 'realtime']

export const TabNav = ({ activeTab, onTabChange }) => {
  return (
    <section className="tab-shell">
      <div className="tab-strip">
        <button className={activeTab === 'dashboard' ? 'tab active' : 'tab'} onClick={() => onTabChange('dashboard')}>
          Dashboard
        </button>
        <button className={activeTab === 'single' ? 'tab active' : 'tab'} onClick={() => onTabChange('single')}>
          Single Analysis
        </button>
        <button className={activeTab === 'batch' ? 'tab active' : 'tab'} onClick={() => onTabChange('batch')}>
          Batch Upload
        </button>
        <button className={activeTab === 'realtime' ? 'tab active' : 'tab'} onClick={() => onTabChange('realtime')}>
          Realtime Simulator
        </button>
      </div>
    </section>
  )
}
