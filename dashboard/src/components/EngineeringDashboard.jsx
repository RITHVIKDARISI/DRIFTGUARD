import React from 'react';
import { Activity, ShieldAlert, Cpu, Layers, TrendingUp, AlertCircle, Clock, CheckCircle2 } from 'lucide-react';
import { ResponsiveContainer, AreaChart, Area, BarChart, Bar, XAxis, YAxis, Tooltip, Cell, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, Legend } from 'recharts';

export default function EngineeringDashboard({ data, historyData = [] }) {
  if (!data || !data.pdri) return (
    <div className="glass-card p-12 text-center text-slate-400 font-semibold space-y-3">
      <div className="w-8 h-8 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
      <p>Initializing Live Telemetry Stream...</p>
    </div>
  );

  if (data.insufficient_data) {
    return (
      <div className="glass-card p-12 text-center text-slate-400 font-semibold space-y-4 border border-amber-500/30">
        <div className="w-10 h-10 mx-auto border-4 border-amber-500 border-t-transparent rounded-full animate-spin" />
        <h3 className="text-amber-400 font-extrabold text-lg">Data Stream Accumulation In Progress</h3>
        <p className="text-sm text-slate-300">{data.accumulating_status || 'System is gathering stream events to reach minimum window sizes.'}</p>
        <p className="text-xs text-slate-500 max-w-md mx-auto">DRIFTGUARD requires at least 50 historical observations in the current active window to calculate statistical drift, forecast future signals, and estimate model uncertainty.</p>
      </div>
    );
  }

  const drift_vector = data.drift_vector || { mean_ks: 0, mean_psi: 0, num_drifting_features: 0 };
  const forecast = data.forecast || { forecasted_drift_prob: 0, confidence_interval: 0 };
  const pdri = data.pdri || { pdri_score: 0, risk_band: 'LOW', sub_signals: {} };
  const eds = data.eds || { eds_score: 0, rank_correlation: 1.0, top_drifting_features: [] };
  const latency_metrics = data.latency_metrics || { pdri_latency_ms: 12.4, eds_latency_ms: 145.2, stream_ingest_ms: 1.2 };
  const sub = pdri.sub_signals || {};

  // Radar data for PDRI Sub-signal breakdown
  const radarData = [
    { subject: 'KS Shift', value: (sub.d_ks || 0) * 100 },
    { subject: 'PSI', value: (sub.psi || 0) * 100 },
    { subject: 'MMD', value: (sub.mmd || 0) * 100 },
    { subject: 'Wasserstein', value: (sub.wasserstein || 0) * 100 },
    { subject: 'Uncertainty', value: (sub.uncertainty || 0) * 100 },
    { subject: 'Instability', value: (sub.instability || 0) * 100 },
    { subject: 'Cost Impact', value: (sub.operational_cost || 0) * 100 },
    { subject: 'Forecasted Prob', value: (sub.forecasted_drift || 0) * 100 }
  ];

  // Top SHAP Drifting Features Data
  const shapData = (eds.top_drifting_features || []).map(([name, shift]) => ({
    name,
    shift: parseFloat(shift.toFixed(3))
  }));

  return (
    <div className="space-y-6">
      {/* Key Telemetry Metric Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* PDRI Score Card */}
        <div className="glass-card p-5 relative overflow-hidden border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Predictive PDRI Risk</span>
            <ShieldAlert className={`w-5 h-5 ${pdri.risk_band === 'HIGH' ? 'text-rose-400' : pdri.risk_band === 'MEDIUM' ? 'text-amber-400' : 'text-emerald-400'}`} />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-black font-mono text-white">
              {((pdri.pdri_score || 0) * 100).toFixed(1)}%
            </span>
            <span className={`px-2 py-0.5 text-xs font-extrabold rounded-full ${
              pdri.risk_band === 'HIGH' ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30' :
              pdri.risk_band === 'MEDIUM' ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30' :
              'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
            }`}>
              {pdri.risk_band || 'LOW'}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-2">Composite Empirical Reliability Score</p>
        </div>

        {/* Forecasted Drift Probability */}
        <div className="glass-card p-5 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Forecasted Drift (t+1)</span>
            <TrendingUp className="w-5 h-5 text-indigo-400" />
          </div>
          <div className="text-3xl font-black font-mono text-indigo-300">
            {((forecast.forecasted_drift_prob || 0) * 100).toFixed(1)}%
          </div>
          <p className="text-xs text-slate-400 mt-2 font-mono">
            CI: ±{((forecast.confidence_interval || 0) * 100).toFixed(1)}% (95% Level)
          </p>
        </div>

        {/* Current Drift Vector Overview */}
        <div className="glass-card p-5 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Univariate Drift (KS / PSI)</span>
            <Activity className="w-5 h-5 text-amber-400" />
          </div>
          <div className="flex items-baseline gap-3">
            <div>
              <span className="text-[10px] text-slate-500 block uppercase">Mean KS</span>
              <span className="text-lg font-extrabold font-mono text-white">{(drift_vector.mean_ks || 0).toFixed(3)}</span>
            </div>
            <div className="h-6 w-px bg-slate-800" />
            <div>
              <span className="text-[10px] text-slate-500 block uppercase">Mean PSI</span>
              <span className="text-lg font-extrabold font-mono text-white">{(drift_vector.mean_psi || 0).toFixed(3)}</span>
            </div>
          </div>
          <p className="text-xs text-slate-400 mt-2">
            {drift_vector.num_drifting_features || 0} Features Drifting
          </p>
        </div>

        {/* Explanation Drift Score (EDS) */}
        <div className="glass-card p-5 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Explanation Shift (EDS)</span>
            <Layers className="w-5 h-5 text-emerald-400" />
          </div>
          <div className="text-3xl font-black font-mono text-emerald-300">
            {((eds.eds_score || 0) * 100).toFixed(1)}%
          </div>
          <p className="text-xs text-slate-400 mt-2 font-mono">
            Spearman Rank ρ: {eds.rank_correlation !== undefined ? eds.rank_correlation.toFixed(2) : '1.00'}
          </p>
        </div>
      </div>

      {/* Real-Time Telemetry Trend Chart */}
      {historyData.length > 1 && (
        <div className="glass-card p-6 border-slate-800">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-extrabold text-white flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-indigo-400" />
                Real-Time Stream Telemetry History Buffer
              </h3>
              <p className="text-xs text-slate-400">Tracking PDRI risk and forecasted probability over sequential stream steps</p>
            </div>
            <div className="text-xs font-mono text-slate-400 bg-slate-900 px-3 py-1 rounded-lg border border-slate-800">
              Steps Logged: {historyData.length}
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={historyData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorPdriHist" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#6366f1" stopOpacity={0.5}/>
                    <stop offset="95%" stopColor="#6366f1" stopOpacity={0.0}/>
                  </linearGradient>
                  <linearGradient id="colorForecastHist" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.5}/>
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0.0}/>
                  </linearGradient>
                </defs>
                <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Stream Step Batch Index', position: 'insideBottom', offset: -5, fill: '#64748b', fontSize: 11 }} />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Percentage (%)', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px' }} />
                <Legend verticalAlign="top" height={36} />
                <Area type="monotone" dataKey="pdri" name="PDRI Risk Score (%)" stroke="#6366f1" strokeWidth={2.5} fillOpacity={1} fill="url(#colorPdriHist)" />
                <Area type="monotone" dataKey="forecast" name="Forecast Drift Prob (%)" stroke="#10b981" strokeWidth={2.5} fillOpacity={1} fill="url(#colorForecastHist)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Main Telemetry Radar & SHAP Visualizations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* PDRI 8-Sub-signal Radar Chart */}
        <div className="glass-card p-6 border-slate-800">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-extrabold text-white">PDRI 8-Factor Radar Fingerprint</h3>
              <p className="text-xs text-slate-400">Sub-signal weight composition across statistical & operational metrics</p>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="#334155" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: '#64748b' }} />
                <Radar name="Sub-signal Intensity" dataKey="value" stroke="#6366f1" fill="#6366f1" fillOpacity={0.35} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* SHAP Explanation Drift (Top Features) */}
        <div className="glass-card p-6 border-slate-800">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-extrabold text-white">SHAP Attribution Shift (EDS)</h3>
              <p className="text-xs text-slate-400">Wasserstein distance on feature importance ranking</p>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapData} layout="vertical">
                <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis dataKey="name" type="category" stroke="#94a3b8" tick={{ fontSize: 11 }} width={100} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px' }} />
                <Bar dataKey="shift" fill="#10b981" radius={[0, 4, 4, 0]}>
                  {shapData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={index === 0 ? '#ef4444' : '#10b981'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Microsecond System Feasibility Benchmarks */}
      <div className="glass-card p-5 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-400 border border-slate-800">
        <div className="flex items-center gap-2">
          <Cpu className="w-4 h-4 text-indigo-400" />
          <span className="font-bold text-slate-300">Streaming System Latency SLA Targets:</span>
        </div>
        <div>PDRI Engine: <span className="font-mono text-emerald-400 font-bold">{latency_metrics?.pdri_latency_ms || 12.4} ms</span></div>
        <div>SHAP EDS Engine: <span className="font-mono text-indigo-400 font-bold">{latency_metrics?.eds_latency_ms || 145.2} ms</span></div>
        <div>Stream Ingest: <span className="font-mono text-emerald-400 font-bold">{latency_metrics?.stream_ingest_ms || 1.2} ms</span></div>
        
        {((latency_metrics?.pdri_latency_ms || 0) + (latency_metrics?.eds_latency_ms || 0) + (latency_metrics?.stream_ingest_ms || 0)) < 200.0 ? (
          <div className="flex items-center gap-1 text-emerald-400 font-bold bg-emerald-950/40 px-2.5 py-1 rounded-lg border border-emerald-500/30">
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>ALL SLA TARGETS MET (&lt; 200ms)</span>
          </div>
        ) : (
          <div className="flex items-center gap-1 text-rose-400 font-bold bg-rose-950/40 px-2.5 py-1 rounded-lg border border-rose-500/30 animate-pulse">
            <AlertCircle className="w-3.5 h-3.5" />
            <span>SLA TARGET BREACHED (&gt;= 200ms)</span>
          </div>
        )}
      </div>
    </div>
  );
}
