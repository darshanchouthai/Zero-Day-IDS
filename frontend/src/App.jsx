import { useEffect, useMemo, useRef, useState } from 'react'
import { Header } from './components/Header'
import { TabNav } from './components/TabNav'
import { Dashboard } from './components/Dashboard'
import { SingleAnalysis } from './components/SingleAnalysis'
import { BatchUpload } from './components/BatchUpload'
import { RealtimeSimulator } from './components/RealtimeSimulator'
import { SidePanel } from './components/SidePanel'
import { parseJSON, parseCSV, buildSamplePayload } from './utils'

const API_BASE = '/api'
const TAB_KEYS = ['dashboard', 'single', 'batch', 'realtime']

function App() {
  const [tab, setTab] = useState('dashboard')
  const [status, setStatus] = useState(null)
  const [schema, setSchema] = useState(null)
  const [payload, setPayload] = useState(JSON.stringify({ feature_dict: {} }, null, 2))
  const [batchText, setBatchText] = useState('')
  const [batchFileName, setBatchFileName] = useState('')
  const [batchResults, setBatchResults] = useState([])
  const [batchAnalytics, setBatchAnalytics] = useState(null)
  const [singleResult, setSingleResult] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const [sessionMetrics, setSessionMetrics] = useState({
    predictions: 0,
    anomalies: 0,
    attackCounts: {},
    averageLatencyMs: 0,
    lastSeen: null
  })
  const [realtimeRunning, setRealtimeRunning] = useState(false)
  const [realtimeEvents, setRealtimeEvents] = useState([])
  const [alerts, setAlerts] = useState([])
  const [domainFilter, setDomainFilter] = useState('')
  const [sourceFilter, setSourceFilter] = useState('')
  const [destinationFilter, setDestinationFilter] = useState('')
  const [realtimeSpeed, setRealtimeSpeed] = useState(800)
  const realtimeRef = useRef(null)

  // Initialize
  useEffect(() => {
    fetchStatus()
    fetchSchema()
  }, [])

  useEffect(() => {
    setPayload(JSON.stringify(buildSamplePayload(schema), null, 2))
  }, [schema])

  // Computed values
  const monitorFilter = useMemo(() => {
    const filter = {}
    if (domainFilter.trim()) filter.domain = domainFilter.trim()
    if (sourceFilter.trim()) filter.src_ip = sourceFilter.trim()
    if (destinationFilter.trim()) filter.dst_ip = destinationFilter.trim()
    return Object.keys(filter).length ? filter : null
  }, [domainFilter, sourceFilter, destinationFilter])

  const activeTab = TAB_KEYS.includes(tab) ? tab : 'dashboard'

  // API Calls
  const fetchStatus = async () => {
    try {
      const response = await fetch(`${API_BASE}/status`)
      const data = await response.json()
      setStatus(data)
    } catch {
      setStatus(null)
      setError('Unable to load backend status. Start the Flask API first.')
    }
  }

  const fetchSchema = async () => {
    try {
      const response = await fetch(`${API_BASE}/metadata`)
      const data = await response.json()
      setSchema(data)
    } catch {
      setSchema(null)
    }
  }

  // Alert helpers
  const playAlert = () => {
    if (!window.AudioContext) return
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)()
    const oscillator = audioCtx.createOscillator()
    oscillator.type = 'sine'
    oscillator.frequency.setValueAtTime(440, audioCtx.currentTime)
    oscillator.connect(audioCtx.destination)
    oscillator.start()
    oscillator.stop(audioCtx.currentTime + 0.12)
  }

  const addAlert = (item) => {
    if (!item || item.alert_level === 'NONE') return
    setAlerts((current) => [item, ...current].slice(0, 20))
    playAlert()
  }

  const recordSession = (result, latencyMs) => {
    if (!result) return
    setSessionMetrics((current) => {
      const attackCounts = { ...current.attackCounts }
      const label = result.attack_class || 'Unknown'
      attackCounts[label] = (attackCounts[label] || 0) + 1

      const total = current.predictions + 1
      const averageLatencyMs = total
        ? (current.averageLatencyMs * current.predictions + latencyMs) / total
        : latencyMs

      return {
        predictions: total,
        anomalies: current.anomalies + (result.is_anomaly ? 1 : 0),
        attackCounts,
        averageLatencyMs,
        lastSeen: new Date().toISOString()
      }
    })
  }

  // Single prediction
  const handlePredict = async (event) => {
    event?.preventDefault()
    setLoading(true)
    setError(null)
    setSingleResult(null)

    const payloadValue = parseJSON(payload)
    if (!payloadValue) {
      setError('Payload is not valid JSON. Fix the syntax before sending.')
      setLoading(false)
      return
    }

    if (monitorFilter) payloadValue.filter = monitorFilter

    try {
      const start = performance.now()
      const response = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payloadValue)
      })
      const json = await response.json()
      if (!json.success) {
        setError(json.error || 'Prediction API returned an error.')
      } else {
        const latency = performance.now() - start
        setSingleResult(json.prediction)
        recordSession(json.prediction, latency)
        addAlert({ ...json.prediction, source: 'single' })
      }
    } catch {
      setError('Unable to connect to the backend. Is the API running?')
    }
    setLoading(false)
  }

  const handleLoadSample = () => {
    setPayload(JSON.stringify(buildSamplePayload(schema), null, 2))
    setSingleResult(null)
    setError(null)
  }

  // Batch prediction
  const formatBatchPayload = () => {
    const raw = batchText.trim()
    if (!raw) return null
    const json = parseJSON(raw)
    if (json) {
      if (Array.isArray(json)) return { samples: json }
      if (json.samples) return json
      return json
    }
    if (raw.includes(',')) {
      const samples = parseCSV(raw)
      if (samples.length) return { samples }
    }
    return null
  }

  const updateAlertsFromAnalytics = (analytics) => {
    if (!analytics?.alerts?.length) return
    analytics.alerts.forEach((item) => addAlert({ ...item, source: 'batch' }))
  }

  const handleBatchFile = async (file) => {
    if (!file) return
    setBatchFileName(file.name)
    const text = await file.text()
    setBatchText(text)
  }

  const handleBatchPredict = async () => {
    setLoading(true)
    setError(null)
    setBatchResults([])
    setBatchAnalytics(null)

    const payloadValue = formatBatchPayload()
    if (!payloadValue) {
      setError('Batch input format not recognized. Use JSON array, JSON payload, or CSV.')
      setLoading(false)
      return
    }

    if (monitorFilter) payloadValue.filter = monitorFilter

    try {
      const start = performance.now()
      const response = await fetch(`${API_BASE}/predict/batch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payloadValue)
      })
      const json = await response.json()
      if (!json.success) {
        setError(json.error || 'Batch prediction failed.')
      } else {
        const latency = performance.now() - start
        setBatchResults(json.predictions || [])
        setBatchAnalytics(json.analytics || null)
        json.predictions?.forEach((item) => recordSession(item, latency / Math.max(json.predictions.length, 1)))
        updateAlertsFromAnalytics(json.analytics)
      }
    } catch {
      setError('Unable to connect to the backend. Is the API running?')
    }
    setLoading(false)
  }

  const handleBatchClear = () => {
    setBatchText('')
    setBatchFileName('')
    setBatchResults([])
    setBatchAnalytics(null)
    setError(null)
  }

  // Realtime simulation
  const buildRealtimeSamples = () => {
    const payloadValue = parseJSON(batchText)
    if (payloadValue && Array.isArray(payloadValue)) return payloadValue
    if (payloadValue && payloadValue.samples && Array.isArray(payloadValue.samples)) return payloadValue.samples
    if (batchText.trim().includes(',')) return parseCSV(batchText)
    return []
  }

  const startRealtime = () => {
    if (realtimeRunning) return
    setError(null)
    const samples = buildRealtimeSamples()
    if (!samples.length) {
      setError('Provide at least one payload list or CSV rows to simulate realtime traffic.')
      return
    }

    setRealtimeEvents([])
    setRealtimeRunning(true)
    let index = 0

    realtimeRef.current = setInterval(async () => {
      const row = samples[index]
      try {
        const payloadValue = { ...row }
        if (monitorFilter) payloadValue.filter = monitorFilter

        const response = await fetch(`${API_BASE}/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payloadValue)
        })
        const json = await response.json()
        if (json.success) {
          const event = { id: `${Date.now()}-${index}`, input: row, output: json.prediction }
          setRealtimeEvents((events) => [event, ...events].slice(0, 30))
          recordSession(json.prediction, realtimeSpeed)
          addAlert({ ...json.prediction, source: 'realtime' })
        }
      } catch {
        setError('Realtime simulation failed to contact the backend.')
        stopRealtime()
      }

      index += 1
      if (index >= samples.length) stopRealtime()
    }, realtimeSpeed)
  }

  const stopRealtime = () => {
    clearInterval(realtimeRef.current)
    realtimeRef.current = null
    setRealtimeRunning(false)
  }

  // Render
  return (
    <div className="page-shell">
      <Header status={status} />
      <TabNav activeTab={activeTab} onTabChange={setTab} />

      <main className="content-grid dashboard-grid">
        <section className="panel card main-panel">
          {activeTab === 'dashboard' && (
            <Dashboard 
              sessionMetrics={sessionMetrics} 
              batchAnalytics={batchAnalytics}
              alerts={alerts}
            />
          )}

          {activeTab === 'single' && (
            <SingleAnalysis
              payload={payload}
              setPayload={setPayload}
              loading={loading}
              error={error}
              singleResult={singleResult}
              schema={schema}
              domainFilter={domainFilter}
              setDomainFilter={setDomainFilter}
              sourceFilter={sourceFilter}
              setSourceFilter={setSourceFilter}
              destinationFilter={destinationFilter}
              setDestinationFilter={setDestinationFilter}
              onPredict={handlePredict}
              onLoadSample={handleLoadSample}
            />
          )}

          {activeTab === 'batch' && (
            <BatchUpload
              batchText={batchText}
              setBatchText={setBatchText}
              batchFileName={batchFileName}
              loading={loading}
              error={error}
              domainFilter={domainFilter}
              setDomainFilter={setDomainFilter}
              sourceFilter={sourceFilter}
              setSourceFilter={setSourceFilter}
              destinationFilter={destinationFilter}
              setDestinationFilter={setDestinationFilter}
              batchAnalytics={batchAnalytics}
              batchResults={batchResults}
              onBatchFile={handleBatchFile}
              onBatchPredict={handleBatchPredict}
              onClear={handleBatchClear}
            />
          )}

          {activeTab === 'realtime' && (
            <RealtimeSimulator
              batchText={batchText}
              setBatchText={setBatchText}
              loading={loading}
              error={error}
              domainFilter={domainFilter}
              setDomainFilter={setDomainFilter}
              sourceFilter={sourceFilter}
              setSourceFilter={setSourceFilter}
              destinationFilter={destinationFilter}
              setDestinationFilter={setDestinationFilter}
              realtimeSpeed={realtimeSpeed}
              setRealtimeSpeed={setRealtimeSpeed}
              realtimeRunning={realtimeRunning}
              onStartRealtime={startRealtime}
              onStopRealtime={stopRealtime}
              realtimeEvents={realtimeEvents}
            />
          )}
        </section>

        <SidePanel
          status={status}
          schema={schema}
          monitorFilter={monitorFilter}
          domainFilter={domainFilter}
          sourceFilter={sourceFilter}
          destinationFilter={destinationFilter}
        />
      </main>

      <footer className="footer">
        <p>Real-time detection via model inference. The dashboard helps you analyze network traffic, target domains, and visualize threat metrics quickly.</p>
      </footer>
    </div>
  )
}

export default App
