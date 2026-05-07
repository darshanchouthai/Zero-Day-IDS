# Frontend Architecture - Zero-Day IDS Dashboard

## Overview

The frontend has been refactored from a monolithic `App.jsx` into a modular component-based architecture for better maintainability and understanding of the code flow.

## Directory Structure

```
frontend/src/
├── App.jsx                          # Main app component (orchestrator)
├── utils.js                         # Utility functions (parseJSON, parseCSV, etc.)
├── styles.css                       # Global styling
└── components/
    ├── Header.jsx                   # Hero header with backend status
    ├── TabNav.jsx                   # Tab navigation strip
    ├── Dashboard.jsx                # Dashboard tab (metrics, alerts, distributions)
    ├── SingleAnalysis.jsx           # Single traffic analysis tab
    ├── BatchUpload.jsx              # Batch file upload tab
    ├── RealtimeSimulator.jsx        # Realtime traffic simulator tab
    ├── SidePanel.jsx                # Side metadata panel
    ├── AlertFeed.jsx                # Alert list display
    ├── MetricGrid.jsx               # Reusable metric cards grid
    ├── ChartPanel.jsx               # Attack distribution chart
    └── TopNetworkStats.jsx          # Top domains/IPs display
```

## Component Breakdown

### 1. **App.jsx** - Main Orchestrator
- **Purpose**: Central state management and API orchestration
- **Responsibilities**:
  - Manages all state (tab, predictions, alerts, filters, etc.)
  - Handles all API calls (predict, batch, status, metadata)
  - Coordinates event handlers
  - Renders major sections and delegates to sub-components
- **State Managed**:
  - `tab`: Current active tab
  - `status`, `schema`: Backend metadata
  - `payload`, `batchText`: User input
  - `sessionMetrics`: Session statistics
  - `alerts`: Alert feed
  - `domainFilter`, `sourceFilter`, `destinationFilter`: Network monitoring filters
  - `realtimeEvents`: Simulated traffic stream

### 2. **Header.jsx** - Page Header
- **Props**: `status`
- **Displays**:
  - Hero section with title and description
  - Backend status indicator (Online/Offline)

### 3. **TabNav.jsx** - Tab Navigation
- **Props**: `activeTab`, `onTabChange`
- **Tabs**: Dashboard, Single Analysis, Batch Upload, Realtime Simulator

### 4. **Dashboard.jsx** - Summary Dashboard
- **Props**: `sessionMetrics`, `batchAnalytics`, `alerts`
- **Shows**:
  - Live metrics (predictions, anomaly rate, latency, alerts)
  - Attack distribution bar chart
  - Top domains, source IPs, destination IPs
  - Recent alert feed

### 5. **SingleAnalysis.jsx** - Single Packet Analysis
- **Props**: All single prediction controls and state
- **Features**:
  - Domain/IP filter inputs (monitor specific traffic)
  - JSON payload textarea
  - Load sample button
  - Inference result display

### 6. **BatchUpload.jsx** - Batch Prediction
- **Props**: Batch input, results, analytics
- **Features**:
  - File upload for JSON/CSV
  - Paste batch input
  - Batch analytics metrics
  - Results table preview
  - Domain/IP filtering

### 7. **RealtimeSimulator.jsx** - Traffic Stream Simulation
- **Props**: Realtime simulation controls
- **Features**:
  - Stream input (JSON or CSV)
  - Interval speed slider (250-2000ms)
  - Start/stop simulation
  - Live event stream table
  - Domain/IP filtering

### 8. **SidePanel.jsx** - Metadata & Monitor
- **Props**: `status`, `schema`, `monitorFilter`, filters
- **Shows**:
  - Model metadata (feature count, classes, backend status)
  - Active monitor filters applied
  - Attack class labels
  - Usage guide

### 9. **AlertFeed.jsx** - Alert Display
- **Props**: `alerts`
- **Shows**:
  - Recent high/medium alerts (up to 8)
  - Alert level, class, reason, metadata (domain/IP)
  - Color-coded by severity

### 10. **Utility Components**
- **MetricGrid.jsx**: Reusable metric cards (flexible data structure)
- **ChartPanel.jsx**: Reusable bar chart display
- **TopNetworkStats.jsx**: 3-column layout for domains/IPs

### 11. **utils.js** - Shared Functions
- `parseJSON(value)`: Safe JSON parsing
- `parseCSV(csvText)`: CSV to array of objects
- `buildSamplePayload(schema)`: Generate sample payload from schema

## Data Flow

```
App.jsx (State Management)
    ├─→ fetchStatus() / fetchSchema()     [API calls on mount]
    ├─→ handlePredict()                   [Single analysis]
    ├─→ handleBatchPredict()              [Batch processing]
    ├─→ startRealtime() / stopRealtime()  [Stream simulation]
    ├─→ addAlert()                        [Alert management]
    └─→ recordSession()                   [Metrics recording]

Header Component
    └─→ Displays status from App
    
TabNav Component
    └─→ Switches between tabs via setTab()

Dashboard Component (Tab: 'dashboard')
    ├─→ SessionMetrics display
    ├─→ MetricGrid (reusable)
    ├─→ ChartPanel (attack distribution)
    ├─→ TopNetworkStats (domains/IPs)
    └─→ AlertFeed (recent alerts)

SingleAnalysis Component (Tab: 'single')
    ├─→ Input: payload, filters
    ├─→ Handler: onPredict()
    └─→ Output: singleResult display

BatchUpload Component (Tab: 'batch')
    ├─→ Input: batchText or file
    ├─→ Filters: domain/IP monitoring
    ├─→ Handler: onBatchPredict()
    └─→ Output: batchAnalytics, batchResults

RealtimeSimulator Component (Tab: 'realtime')
    ├─→ Input: batchText (array or CSV)
    ├─→ Control: realtimeSpeed slider
    ├─→ Handler: startRealtime() / stopRealtime()
    └─→ Output: realtimeEvents stream

SidePanel Component
    ├─→ Model metadata display
    ├─→ Active monitor filter indicator
    ├─→ Attack class labels
    └─→ Usage guide
```

## Key Features

### 1. **Domain/IP Monitoring**
- Available in all tabs (Single, Batch, Realtime)
- Filters applied to all predictions via `monitorFilter` object
- Attached to API request as `filter` property
- Backend responds with analytics on filtered traffic

### 2. **Alert System**
- Audio playback on high/medium alerts (browser AudioContext)
- Alert feed maintains last 20 alerts
- Alerts include: class, reason, level, metadata
- Color-coded by severity (high, medium, low, none)

### 3. **Session Metrics**
- Tracks across all prediction modes
- Records: total predictions, anomalies, attack distribution, latency
- Updates on each prediction

### 4. **Batch Analytics**
- Returns attack distribution, top domains/IPs, alert counts
- Analytics displayed in dashboard and batch tab
- Triggers alerts based on backend response

## Component Props Flow

### From App → Components
```
App State                    → Component Prop
─────────────────────────────────────────
tab                          → TabNav (activeTab)
status                       → Header, SidePanel
sessionMetrics               → Dashboard
batchAnalytics, alerts       → Dashboard
payload, setPayload, etc.    → SingleAnalysis
batchText, batchResults      → BatchUpload
realtimeEvents, speed        → RealtimeSimulator
monitorFilter, filters       → SidePanel
```

### From Components → App
```
Component Event              → App Handler
─────────────────────────────────────────
onTabChange                  → setTab()
onPredict                    → handlePredict()
onLoadSample                 → handleLoadSample()
onBatchFile                  → handleBatchFile()
onBatchPredict               → handleBatchPredict()
onStartRealtime              → startRealtime()
onStopRealtime               → stopRealtime()
```

## API Endpoints Used

- `GET /api/status` - Backend status check
- `GET /api/metadata` - Model schema/metadata
- `POST /api/predict` - Single prediction (with optional filter)
- `POST /api/predict/batch` - Batch predictions (with optional filter)

## Styling Notes

- Global styles in `styles.css`
- BEM-like class naming convention
- Dark glassmorphism theme with animations
- Responsive grid layout for metrics and tables

## Performance Considerations

- Components use `useMemo` for expensive computations
- Realtime simulation uses `setInterval` (managed by `useRef`)
- Batch results limited to first 10 rows display (full results in state)
- Alert feed capped at 20 entries

## Future Enhancements

- Extract API calls into a custom `useApi` hook
- Add context API for global state management
- Create custom hooks for realtime simulation logic
- Add E2E tests for data flow
- Implement error boundary component
- Add lazy loading for large datasets
