import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import DomainSelectionHub from './components/DomainSelectionHub';
import ControlsPanel from './components/ControlsPanel';
import DatasetDriftInspector from './components/DatasetDriftInspector';
import EngineeringDashboard from './components/EngineeringDashboard';
import BusinessDashboard from './components/BusinessDashboard';
import AdminDashboard from './components/AdminDashboard';
import BenchmarkView from './components/BenchmarkView';
import ErrorBoundary from './components/ErrorBoundary';
import {
  fetchStatus,
  fetchDatasetDrift,
  switchDomain,
  streamStep,
  fetchEngineeringDashboard,
  fetchBusinessDashboard,
  fetchAdminDashboard,
  fetchBenchmarkResults
} from './services/api';

export default function App() {
  const [activeDomain, setActiveDomain] = useState(null); // Domain-First workflow: null initially
  const [activeView, setActiveView] = useState('dataset-drift'); // Default view
  const [isStreaming, setIsStreaming] = useState(true);
  const [streamSpeed, setStreamSpeed] = useState(1000); // 1000ms default interval
  const [driftSeverity, setDriftSeverity] = useState(0.0);
  const [data, setData] = useState(null);
  const [historyData, setHistoryData] = useState([]);
  const [loading, setLoading] = useState(false);

  // Helper to record history point for telemetry trend line chart
  const recordHistory = (res) => {
    if (!res || !res.pdri) return;
    const pdriVal = (res.pdri.pdri_score || 0) * 100;
    const fcVal = ((res.forecast?.forecasted_drift_prob) || 0) * 100;
    const stepCount = res.processed_events || 0;

    setHistoryData((prev) => {
      const updated = [...prev, { step: stepCount, pdri: parseFloat(pdriVal.toFixed(1)), forecast: parseFloat(fcVal.toFixed(1)) }];
      return updated.slice(-30); // Keep last 30 points
    });
  };

  // Stream loop for live telemetry views
  useEffect(() => {
    let interval = null;
    if (activeDomain && isStreaming && activeView !== 'dataset-drift' && activeView !== 'benchmark') {
      interval = setInterval(async () => {
        try {
          const res = await streamStep(100, driftSeverity);
          setData(res);
          recordHistory(res);
        } catch (err) {
          console.error("Stream step error:", err);
        }
      }, streamSpeed);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [activeDomain, isStreaming, driftSeverity, activeView, streamSpeed]);

  // Load view data when domain or view changes
  useEffect(() => {
    if (!activeDomain) return;

    async function loadData() {
      setLoading(true);
      setData(null); // Reset view data to prevent schema mismatch crash between views
      try {
        if (activeView === 'dataset-drift') {
          const res = await fetchDatasetDrift(activeDomain);
          setData(res);
        } else if (activeView === 'benchmark') {
          const res = await fetchBenchmarkResults();
          setData(res);
        } else if (activeView === 'engineering') {
          const res = await fetchEngineeringDashboard();
          setData(res);
          recordHistory(res);
        } else if (activeView === 'business') {
          const res = await fetchBusinessDashboard();
          setData(res);
        } else if (activeView === 'admin') {
          const res = await fetchAdminDashboard();
          setData(res);
        }
      } catch (err) {
        console.error("Error loading view data:", err);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, [activeView, activeDomain]);

  const handleSelectDomain = async (domainId) => {
    setActiveDomain(domainId);
    setHistoryData([]);
    setData(null);
    try {
      if (activeView === 'dataset-drift') {
        const res = await fetchDatasetDrift(domainId);
        setData(res);
      } else {
        const res = await switchDomain(domainId);
        setData(res.state);
        recordHistory(res.state);
      }
    } catch (err) {
      console.error("Failed to select domain:", err);
    }
  };

  const handleDomainChange = async (newDomain) => {
    setActiveDomain(newDomain);
    setHistoryData([]);
    setData(null);
    try {
      if (activeView === 'dataset-drift') {
        const res = await fetchDatasetDrift(newDomain);
        setData(res);
      } else {
        const res = await switchDomain(newDomain);
        setData(res.state);
        recordHistory(res.state);
      }
    } catch (err) {
      console.error("Failed to switch domain:", err);
    }
  };

  const handleResetDomain = () => {
    setActiveDomain(null);
    setData(null);
    setHistoryData([]);
  };

  const handleStepBatch = async (batchSize) => {
    try {
      const res = await streamStep(batchSize, driftSeverity);
      setData(res);
      recordHistory(res);
    } catch (err) {
      console.error("Failed to step batch:", err);
    }
  };

  const handleInjectDrift = async (severity) => {
    setDriftSeverity(severity);
    try {
      const res = await streamStep(200, severity);
      setData(res);
      recordHistory(res);
    } catch (err) {
      console.error("Failed to inject drift:", err);
    }
  };

  return (
    <div className="min-h-screen bg-[#07090e] text-slate-100 flex flex-col font-sans selection:bg-indigo-500 selection:text-white">
      <Navbar
        activeDomain={activeDomain}
        onDomainChange={handleDomainChange}
        onResetDomain={handleResetDomain}
        activeView={activeView}
        onViewChange={setActiveView}
        processedEvents={data?.processed_events || 0}
        latencyMetrics={data?.latency_metrics}
        dataSource={data?.data_source}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        {/* Domain-First Workflow: Show Hub if no domain selected */}
        {!activeDomain ? (
          <DomainSelectionHub onSelectDomain={handleSelectDomain} />
        ) : (
          <ErrorBoundary key={`${activeView}-${activeDomain}`}>
            {/* Controls Panel (Shown during live telemetry views) */}
            {activeView !== 'dataset-drift' && activeView !== 'benchmark' && (
              <ControlsPanel
                isStreaming={isStreaming}
                onToggleStream={() => setIsStreaming(!isStreaming)}
                driftSeverity={driftSeverity}
                onDriftSeverityChange={setDriftSeverity}
                onStepBatch={handleStepBatch}
                onInjectDrift={handleInjectDrift}
                eventsProcessed={data?.processed_events || 0}
                streamSpeed={streamSpeed}
                onStreamSpeedChange={setStreamSpeed}
              />
            )}

            {/* Dynamic Role Views */}
            {activeView === 'dataset-drift' && (
              <DatasetDriftInspector
                data={data}
                activeDomain={activeDomain}
                onDomainChange={handleDomainChange}
              />
            )}
            {activeView === 'engineering' && <EngineeringDashboard data={data} historyData={historyData} />}
            {activeView === 'business' && <BusinessDashboard data={data} />}
            {activeView === 'admin' && <AdminDashboard data={data} onRefresh={async () => { const res = await fetchAdminDashboard(); setData(res); }} />}
            {activeView === 'benchmark' && <BenchmarkView data={data} />}
          </ErrorBoundary>
        )}
      </main>

      <footer className="border-t border-slate-800/80 py-4 text-center text-xs text-slate-500 font-mono">
        DRIFTGUARD Platform — Predictive Data Drift Intelligence Framework
      </footer>
    </div>
  );
}
