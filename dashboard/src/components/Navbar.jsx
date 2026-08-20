import React from 'react';
import { ShieldAlert, Database, Activity, DollarSign, Settings, Award, Cpu, LayoutGrid, ArrowLeftRight } from 'lucide-react';

export default function Navbar({ activeDomain, onDomainChange, onResetDomain, activeView, onViewChange, processedEvents = 0, latencyMetrics, dataSource }) {
  const domains = ['Finance', 'Fraud', 'Healthcare', 'Transportation', 'Custom'];
  const views = [
    { id: 'dataset-drift', label: '1. Dataset Drift Inspector', icon: Database },
    { id: 'engineering', label: '2. Live Telemetry', icon: Activity },
    { id: 'business', label: '3. Business Risk & Cost', icon: DollarSign },
    { id: 'admin', label: '4. Admin & Calibration', icon: Settings },
    { id: 'benchmark', label: '5. Research Benchmark (RQ1-RQ4)', icon: Award }
  ];

  return (
    <header className="sticky top-0 z-50 bg-slate-950/90 backdrop-blur-xl border-b border-slate-800/80 px-6 py-3.5 shadow-2xl">
      <div className="max-w-7xl mx-auto flex flex-col xl:flex-row items-center justify-between gap-4">
        {/* Brand & Title */}
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-gradient-to-tr from-indigo-600 via-indigo-500 to-emerald-400 shadow-lg shadow-indigo-500/25">
            <ShieldAlert className="w-6 h-6 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-xl font-black tracking-tight bg-gradient-to-r from-white via-slate-100 to-indigo-300 bg-clip-text text-transparent">
                DRIFTGUARD
              </h1>
            </div>
            <p className="text-xs text-slate-400">Predictive Data Drift Intelligence Platform</p>
          </div>
        </div>

        {/* Domain Selector & Switch Hub Button */}
        <div className="flex flex-wrap items-center justify-center gap-3">
          {/* Data Source Pill */}
          {activeDomain && dataSource && (
            <div className={`hidden md:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900/90 border text-xs font-mono transition-all duration-300 ${
              dataSource.includes('fallback') 
                ? 'border-amber-500/50 bg-amber-950/20 text-amber-400' 
                : dataSource.startsWith('real_') 
                  ? 'border-emerald-500/50 bg-emerald-950/20 text-emerald-400' 
                  : 'border-indigo-500/30 bg-indigo-950/20 text-indigo-300'
            }`}>
              <Database className={`w-3.5 h-3.5 ${
                dataSource.includes('fallback') 
                  ? 'text-amber-400 animate-pulse' 
                  : dataSource.startsWith('real_') 
                    ? 'text-emerald-400 animate-pulse' 
                    : 'text-indigo-400'
              }`} />
              <span>Source:</span>
              <span className="font-bold uppercase">
                {dataSource.replace('_', ' ')}
              </span>
            </div>
          )}

          {/* SLA Pill */}
          {(() => {
            const totalLatency = latencyMetrics
              ? (latencyMetrics.pdri_latency_ms + latencyMetrics.eds_latency_ms + latencyMetrics.stream_ingest_ms)
              : 12.4;
            const isSlaViolated = totalLatency > 200.0;
            return (
              <div className={`hidden md:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900/90 border text-xs font-mono transition-all duration-300 ${
                isSlaViolated ? 'border-red-500/50 bg-red-950/20 text-red-400' : 'border-slate-800 text-slate-400'
              }`}>
                <Cpu className={`w-3.5 h-3.5 ${isSlaViolated ? 'text-red-400 animate-pulse' : 'text-emerald-400'}`} />
                <span>SLA Latency:</span>
                <span className={`${isSlaViolated ? 'text-red-400' : 'text-emerald-400'} font-bold`}>
                  {totalLatency.toFixed(1)}ms {isSlaViolated && '(VIOLATION)'}
                </span>
              </div>
            );
          })()}

          {/* Domain Hub Button */}
          {onResetDomain && (
            <button
              onClick={onResetDomain}
              className="flex items-center gap-2 px-3 py-1.5 text-xs font-bold rounded-xl bg-indigo-950/80 text-indigo-300 border border-indigo-500/40 hover:bg-indigo-900 transition-all shadow-md"
              title="Return to Domain Selection Landing Hub"
            >
              <LayoutGrid className="w-3.5 h-3.5" />
              <span>Domain Hub</span>
            </button>
          )}

          {/* Active Domain Selector */}
          {activeDomain && (
            <div className="flex items-center gap-1 p-1 bg-slate-900/90 rounded-xl border border-slate-800 shadow-inner">
              <span className="px-2 text-xs font-semibold text-slate-400">Domain:</span>
              {domains.map((dom) => (
                <button
                  key={dom}
                  onClick={() => onDomainChange(dom)}
                  className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${
                    activeDomain === dom
                      ? 'bg-gradient-to-r from-indigo-600 to-indigo-500 text-white shadow-md shadow-indigo-600/30 border border-indigo-400/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  {dom}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* View Switcher Tabs (Shown only when domain is active) */}
        {activeDomain && (
          <div className="flex items-center gap-1 bg-slate-900/90 p-1 rounded-xl border border-slate-800 overflow-x-auto max-w-full">
            {views.map((v) => {
              const Icon = v.icon;
              const isActive = activeView === v.id;
              return (
                <button
                  key={v.id}
                  onClick={() => onViewChange(v.id)}
                  className={`flex items-center gap-2 px-3 py-1.5 text-xs font-bold rounded-lg transition-all whitespace-nowrap ${
                    isActive
                      ? 'bg-indigo-950/80 text-indigo-300 border border-indigo-500/40 shadow-md shadow-indigo-500/10'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-indigo-400' : 'text-slate-400'}`} />
                  <span>{v.label}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </header>
  );
}
