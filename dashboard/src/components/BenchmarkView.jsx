import React, { useState } from 'react';
import { Award, Zap, ShieldCheck, Layers, ArrowDownRight } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, Cell } from 'recharts';

export default function BenchmarkView({ data }) {
  const [selectedRq, setSelectedRq] = useState('ALL');

  if (!data) return (
    <div className="glass-card p-12 text-center text-slate-400 font-semibold space-y-3">
      <div className="w-8 h-8 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
      <p>Executing Benchmark Suite across Domains...</p>
    </div>
  );

  const { rq1_detection_delay = {}, rq2_pdri_performance = {}, rq3_eds_early_warning = {}, rq4_cost_mitigation = {} } = data;
  const domains = Object.keys(rq1_detection_delay || {});

  // Dynamic RQ1 items from backend evaluation
  const rq1Items = domains.map((dom) => {
    const r = rq1_detection_delay[dom] || {};
    const dgDelay = r.driftguard_predictive_delay_events ?? null;
    const reactiveDelay = r.reactive_ks_delay_events ?? null;
    const reduction = r.delay_reduction_pct ?? 0.0;
    const leadTime = (reactiveDelay !== null && dgDelay !== null) ? (reactiveDelay - dgDelay) : null;

    return {
      domain: dom,
      DriftGuard: dgDelay,
      ReactiveKS: reactiveDelay,
      Reduction: reduction,
      LeadTime: leadTime
    };
  });

  // Dynamic RQ2 items from backend evaluation
  const rq2Items = domains.map((dom) => {
    const r = rq2_pdri_performance[dom] || {};
    return {
      domain: dom,
      pdri_auc: r.pdri_auc ?? null,
      ks_auc: r.ks_auc ?? null,
      pdri_brier: r.pdri_brier_score ?? null,
      ks_brier: r.ks_only_brier_score ?? null,
      mae: r.forecaster_mae ?? null,
      rmse: r.forecaster_rmse ?? null
    };
  });

  return (
    <div className="space-y-6">
      {/* Publication Banner */}
      <div className="glass-card p-6 bg-gradient-to-r from-indigo-950/50 via-slate-900/80 to-emerald-950/40 border border-indigo-500/30 shadow-2xl">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-3 mb-2">
              <div className="p-2 rounded-xl bg-amber-500/20 text-amber-300 border border-amber-500/30">
                <Award className="w-6 h-6" />
              </div>
              <h2 className="text-xl font-black text-white">
                Empirical Research Benchmark Suite (RQ1 - RQ4)
              </h2>
            </div>
            <p className="text-xs text-slate-300 max-w-3xl">
              Evaluation across production domains (Finance, Fraud, Healthcare, Transportation) comparing predictive multi-metric forecasting against statistical baseline monitors.
            </p>
          </div>

          <div className="flex items-center gap-1 bg-slate-900/90 p-1 rounded-xl border border-slate-800 text-xs font-bold">
            {['ALL', 'RQ1', 'RQ2', 'RQ3', 'RQ4'].map((rq) => (
              <button
                key={rq}
                onClick={() => setSelectedRq(rq)}
                className={`px-3 py-1.5 rounded-lg transition-all ${
                  selectedRq === rq ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30' : 'text-slate-400 hover:text-white'
                }`}
              >
                {rq}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* RQ1: Predictive Delay Reduction */}
      {(selectedRq === 'ALL' || selectedRq === 'RQ1') && (
        <div className="glass-card p-6 border-slate-800 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-extrabold text-white flex items-center gap-2">
                <Zap className="w-4 h-4 text-indigo-400" />
                RQ1 — Detection Delay: Predictive Forecasting vs. Reactive Baselines
              </h3>
              <p className="text-xs text-slate-400">
                Events elapsed from drift onset to detection threshold. Lower delay indicates earlier alert generation.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[11px] font-bold px-2.5 py-1 rounded-lg bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                Computed from Live Evaluator
              </span>
            </div>
          </div>

          {/* RQ1 Delay Chart */}
          {rq1Items.length > 0 ? (
            <div className="h-64 w-full pt-2">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={rq1Items} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <XAxis dataKey="domain" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Detection Delay (Events)', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px' }}
                    formatter={(value, name) => [`${value ?? 'N/A'} events`, name]}
                  />
                  <Legend verticalAlign="top" height={36} />
                  <Bar dataKey="DriftGuard" name="DriftGuard Predictive Delay (Lower is Better)" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ReactiveKS" name="Reactive Baseline Delay" fill="#64748b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="p-8 text-center text-slate-500 text-xs font-mono">No RQ1 experiment data available.</div>
          )}

          {/* Domain Breakdown Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
            {rq1Items.map((item) => (
              <div key={item.domain} className="p-4 bg-slate-900/90 rounded-xl border border-slate-800 space-y-2 shadow-lg">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-black text-slate-300 uppercase tracking-wider">{item.domain}</span>
                  {item.LeadTime !== null && (
                    <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                      +{item.LeadTime} Events Lead
                    </span>
                  )}
                </div>
                <div className="space-y-1.5 font-mono text-xs pt-1">
                  <div className="text-indigo-400 font-bold flex justify-between">
                    <span className="text-slate-400 font-normal">DriftGuard:</span>
                    <span className="font-extrabold text-indigo-300">{item.DriftGuard ?? 'N/A'} events</span>
                  </div>
                  <div className="text-slate-400 flex justify-between">
                    <span className="text-slate-400 font-normal">Reactive KS:</span>
                    <span>{item.ReactiveKS ?? 'N/A'} events</span>
                  </div>
                  <div className="text-emerald-400 font-black text-sm pt-1.5 border-t border-slate-800/80 flex items-center justify-between">
                    <span className="text-xs text-slate-400 font-normal">Delay Reduction:</span>
                    <span>{item.Reduction ? `↓ ${item.Reduction}%` : 'N/A'}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* RQ2: PDRI vs Single Metric Discrimination & Calibration */}
      {(selectedRq === 'ALL' || selectedRq === 'RQ2') && (
        <div className="glass-card p-6 border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-extrabold text-white flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                RQ2 — Multi-Metric PDRI Calibration vs. Single-Metric Baseline
              </h3>
              <p className="text-xs text-slate-400">Comparing Brier Score calibration and ROC-AUC discrimination across domains.</p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
            {rq2Items.map((item) => (
              <div key={item.domain} className="p-4 bg-slate-900/90 rounded-xl border border-slate-800 space-y-2">
                <span className="text-xs font-black text-slate-300 uppercase">{item.domain}</span>
                <div className="space-y-1 font-mono text-xs pt-1">
                  <div className="flex justify-between">
                    <span className="text-slate-400">PDRI AUC:</span>
                    <span className="text-emerald-400 font-bold">{item.pdri_auc ?? 'N/A'}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">KS AUC:</span>
                    <span className="text-slate-400">{item.ks_auc ?? 'N/A'}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">PDRI Brier:</span>
                    <span className="text-indigo-300 font-bold">{item.pdri_brier ?? 'N/A'}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Forecaster MAE:</span>
                    <span className="text-slate-300">{item.mae ?? 'N/A'}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* RQ3 & RQ4 Metrics Grid */}
      {(selectedRq === 'ALL' || selectedRq === 'RQ3' || selectedRq === 'RQ4') && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* RQ3: EDS Lead Time */}
          <div className="glass-card p-6 border-slate-800 space-y-3">
            <h3 className="text-base font-extrabold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-amber-400" />
              RQ3 — Explanation Drift Score (EDS) Attribution Tracking
            </h3>
            <p className="text-xs text-slate-400">Tracks feature attribution Wasserstein shift and Spearman rank correlation over stream.</p>
            <div className="space-y-3 font-mono text-xs pt-2">
              {domains.map((dom) => {
                const eds = rq3_eds_early_warning[dom] || {};
                return (
                  <div key={dom} className="p-3 bg-slate-900/90 rounded-xl flex justify-between items-center border border-slate-800">
                    <span className="text-slate-300 font-bold">{dom}</span>
                    <div className="flex gap-4">
                      <span>EDS: <strong className="text-amber-400">{eds.eds_score ?? 'N/A'}</strong></span>
                      <span>Rank ρ: <strong className="text-indigo-400">{eds.rank_correlation ?? 'N/A'}</strong></span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* RQ4: Cost Mitigation */}
          <div className="glass-card p-6 border-slate-800 space-y-3">
            <h3 className="text-base font-extrabold text-white flex items-center gap-2">
              <ArrowDownRight className="w-4 h-4 text-indigo-400" />
              RQ4 — Cost-Aware Mitigation Utility (USD)
            </h3>
            <p className="text-xs text-slate-400">Decision-theoretic policy optimization balancing failure risk and action cost.</p>
            <div className="space-y-3 font-mono text-xs pt-2">
              {domains.map((dom) => {
                const mit = rq4_cost_mitigation[dom] || {};
                return (
                  <div key={dom} className="p-3 bg-slate-900/90 rounded-xl flex justify-between items-center border border-slate-800">
                    <div>
                      <span className="text-slate-300 font-bold block">{dom}</span>
                      <span className="text-[11px] text-indigo-300 font-sans">{mit.recommended_action ?? 'N/A'}</span>
                    </div>
                    <div className="text-right">
                      <span className="text-emerald-400 font-bold block">
                        {mit.cost_saved_usd !== undefined ? `+$${mit.cost_saved_usd.toLocaleString()}` : 'N/A'}
                      </span>
                      <span className="text-[10px] text-slate-500">Net Expected Benefit</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
