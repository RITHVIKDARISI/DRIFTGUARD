import React, { useState } from 'react';
import { Settings, Sliders, Download, RefreshCw, CheckCircle, Save, Info, ShieldAlert } from 'lucide-react';
import { resetCalibration } from '../services/api';

export default function AdminDashboard({ data, onRefresh }) {
  if (!data) return (
    <div className="glass-card p-12 text-center text-slate-400 font-semibold space-y-3">
      <div className="w-8 h-8 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
      <p>Loading Admin & Calibration Settings...</p>
    </div>
  );

  const active_domain = data.active_domain || data.domain || 'Finance';
  const model_version = data.model_version || 'v2.0.4-prod';
  const current_pdri_weights = data.current_pdri_weights || (data.pdri && data.pdri.weights) || [0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.15];
  const calibration_mode = data.calibration_mode || 'Asynchronous Ground Truth Feedback';
  const last_recalibrated = data.last_recalibrated || 'Never Recalibrated';
  const sub_signals = data.sub_signals || (data.pdri && data.pdri.sub_signals) || {};

  const subSignalNames = [
    'D_KS (Univariate KS)', 'PSI (Population Stability)', 'MMD (Multivariate Kernel)',
    'Wasserstein Distance', 'Uncertainty Variance', '1 - Stability (Instability)',
    'Operational Cost', 'Forecasted Probability'
  ];

  // Weight sliders state initialized from default weights
  const [weights, setWeights] = useState(current_pdri_weights);
  const [exported, setExported] = useState(false);

  const handleWeightChange = (index, newValue) => {
    const updated = [...weights];
    updated[index] = newValue;
    // Normalize weights so they sum to 1.0
    const sum = updated.reduce((a, b) => a + b, 0);
    const normalized = sum > 0 ? updated.map(w => w / sum) : updated;
    setWeights(normalized);
  };

  const handleResetWeights = async () => {
    try {
      await resetCalibration();
      setWeights([0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.15]);
      if (onRefresh) onRefresh();
    } catch (err) {
      console.error("Failed to reset weights on backend:", err);
    }
  };

  // Calculate live composite PDRI with current weights
  const intensities = [
    sub_signals.d_ks || 0.0,
    sub_signals.psi || 0.0,
    sub_signals.mmd || 0.0,
    sub_signals.wasserstein || 0.0,
    sub_signals.uncertainty || 0.0,
    sub_signals.instability || 0.0,
    sub_signals.operational_cost || 0.0,
    sub_signals.forecasted_drift || 0.0
  ];
  const livePdriScore = weights.reduce((acc, w, idx) => acc + w * (intensities[idx] || 0.0), 0);

  const handleExportJson = () => {
    const config = {
      domain: active_domain,
      model_version,
      calibration_mode,
      weights: subSignalNames.map((name, idx) => ({
        sub_signal: name,
        calibrated_weight: weights[idx]
      })),
      timestamp: new Date().toISOString()
    };
    const blob = new Blob([JSON.stringify(config, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `driftguard_${active_domain.toLowerCase()}_calibration.json`;
    a.click();
    setExported(true);
    setTimeout(() => setExported(false), 3000);
  };

  return (
    <div className="space-y-6">
      {/* Overview Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="glass-card p-5 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Model Version</span>
            <Settings className="w-5 h-5 text-indigo-400" />
          </div>
          <div className="text-xl font-bold font-mono text-white">{model_version}</div>
          <p className="text-xs text-slate-400 mt-1">Domain: {active_domain}</p>
        </div>

        <div className="glass-card p-5 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Calibration Strategy</span>
            <RefreshCw className="w-5 h-5 text-emerald-400" />
          </div>
          <div className="text-sm font-bold text-emerald-300">{calibration_mode}</div>
          <p className="text-xs text-slate-400 mt-1">Last Updated: {last_recalibrated}</p>
        </div>

        <div className="glass-card p-5 border-slate-800 flex flex-col justify-between">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Audit Export Package</span>
            <Download className="w-5 h-5 text-amber-400" />
          </div>
          <button
            onClick={handleExportJson}
            className="mt-1 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold rounded-xl transition-all shadow-md shadow-indigo-600/30 flex items-center justify-center gap-2"
          >
            {exported ? <CheckCircle className="w-4 h-4 text-emerald-400" /> : <Download className="w-4 h-4" />}
            <span>{exported ? 'Exported JSON Audit File!' : 'Export Experiment JSON'}</span>
          </button>
        </div>
      </div>

      {/* Sub-signal Interactive Weight Tuner */}
      <div className="glass-card p-6 border-slate-800 space-y-4">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-extrabold text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-indigo-400" />
              PDRI 8-Factor Weight Calibration Tuner
            </h3>
            <p className="text-xs text-slate-400">Interactively adjust empirical weights. Weights auto-normalize to sum to 1.0 (100%).</p>
          </div>

          <div className="flex items-center gap-3">
            <div className="text-xs font-mono bg-slate-900 px-3 py-1.5 rounded-xl border border-slate-800">
              Live PDRI: <span className="text-indigo-300 font-bold">{(livePdriScore * 100).toFixed(1)}%</span>
            </div>
            <button
              onClick={handleResetWeights}
              className="px-3 py-1.5 text-xs font-bold text-slate-400 hover:text-white bg-slate-900 rounded-xl border border-slate-800 hover:bg-slate-800 transition-all"
            >
              Reset Default
            </button>
          </div>
        </div>

        {/* Weights Sliders Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
          {subSignalNames.map((name, idx) => {
            const w = weights[idx] || 0.0;
            const intensity = intensities[idx] || 0.0;
            return (
              <div key={idx} className="p-3.5 bg-slate-900/80 rounded-xl border border-slate-800 space-y-1.5">
                <div className="flex justify-between text-xs font-semibold">
                  <span className="text-slate-300">{name}</span>
                  <span className="font-mono text-indigo-300 font-bold">{(w * 100).toFixed(1)}%</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="0.5"
                  step="0.01"
                  value={w}
                  onChange={(e) => handleWeightChange(idx, parseFloat(e.target.value))}
                  className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>Intensity: {intensity.toFixed(3)}</span>
                  <span>Contrib: {((w * intensity) * 100).toFixed(2)}%</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* PDRI Weight Audit Matrix Table */}
      <div className="glass-card p-6 border-slate-800">
        <h3 className="text-base font-extrabold text-white mb-4">Calibrated Weight & Contribution Audit Table</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="bg-slate-900/90 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
              <tr>
                <th className="py-3 px-4">Sub-signal</th>
                <th className="py-3 px-4">Calibrated Weight (w_i)</th>
                <th className="py-3 px-4">Live Sub-signal Intensity</th>
                <th className="py-3 px-4">Weighted Contribution</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {subSignalNames.map((name, idx) => {
                const w = weights[idx] || 0.0;
                const intensity = intensities[idx] || 0.0;
                const contrib = w * intensity;
                return (
                  <tr key={idx} className="hover:bg-slate-900/40">
                    <td className="py-3 px-4 font-sans font-bold text-white">{name}</td>
                    <td className="py-3 px-4 text-indigo-300 font-bold">{(w * 100).toFixed(1)}%</td>
                    <td className="py-3 px-4 text-slate-300">{intensity.toFixed(3)}</td>
                    <td className="py-3 px-4 text-emerald-400 font-bold">{(contrib * 100).toFixed(2)}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* SLA Latency Violations Audit Log */}
        <div className="glass-card p-6 border-slate-800">
          <h3 className="text-base font-extrabold text-white mb-4 flex items-center gap-2">
            <ShieldAlert className="w-5 h-5 text-red-400" />
            SLA Latency Violations Audit Log (&gt;200ms)
          </h3>
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            {(!data.sla_violations || data.sla_violations.length === 0) ? (
              <p className="text-xs text-slate-500 italic py-4 text-center">No SLA violations recorded. System latency fully compliant.</p>
            ) : (
              <table className="w-full text-left text-[11px] text-slate-300 font-mono">
                <thead className="bg-slate-900/90 text-slate-400 uppercase text-[9px] tracking-wider border-b border-slate-800">
                  <tr>
                    <th className="py-2 px-3">Timestamp</th>
                    <th className="py-2 px-3 text-red-400">Total Latency</th>
                    <th className="py-2 px-3">Ingest</th>
                    <th className="py-2 px-3">PDRI</th>
                    <th className="py-2 px-3">EDS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/40">
                  {data.sla_violations.map((v, idx) => (
                    <tr key={idx} className="hover:bg-slate-900/30">
                      <td className="py-2 px-3 text-slate-400">{v.timestamp}</td>
                      <td className="py-2 px-3 text-red-400 font-bold">{v.total_latency_ms.toFixed(1)}ms</td>
                      <td className="py-2 px-3">{v.stream_ingest_ms.toFixed(1)}ms</td>
                      <td className="py-2 px-3">{v.pdri_latency_ms.toFixed(1)}ms</td>
                      <td className="py-2 px-3">{v.eds_latency_ms.toFixed(1)}ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        {/* Dynamic Weight Recalibration History */}
        <div className="glass-card p-6 border-slate-800">
          <h3 className="text-base font-extrabold text-white mb-4 flex items-center gap-2">
            <RefreshCw className="w-5 h-5 text-emerald-400" />
            PDRI Weight Recalibration History Log
          </h3>
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            {(!data.calibration_history || data.calibration_history.length === 0) ? (
              <p className="text-xs text-slate-500 italic py-4 text-center">No recalibrations recorded yet.</p>
            ) : (
              <table className="w-full text-left text-[11px] text-slate-300 font-mono">
                <thead className="bg-slate-900/90 text-slate-400 uppercase text-[9px] tracking-wider border-b border-slate-800">
                  <tr>
                    <th className="py-2 px-3">Timestamp</th>
                    <th className="py-2 px-3">Method</th>
                    <th className="py-2 px-3">Calibrated Weights (w_1 ... w_8)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/40">
                  {data.calibration_history.map((c, idx) => (
                    <tr key={idx} className="hover:bg-slate-900/30">
                      <td className="py-2 px-3 text-slate-400">{c.timestamp}</td>
                      <td className="py-2 px-3 text-emerald-400 font-bold">{c.calibration_mode.replace("Asynchronous ", "")}</td>
                      <td className="py-2 px-3 text-slate-300 tracking-tighter" title={JSON.stringify(c.weights)}>
                        [{c.weights.map(w => w.toFixed(2)).join(', ')}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
