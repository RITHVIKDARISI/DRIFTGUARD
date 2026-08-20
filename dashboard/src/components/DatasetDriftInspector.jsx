import React, { useState, useMemo } from 'react';
import { Database, AlertTriangle, CheckCircle, BarChart2, Layers, Search, Filter, ArrowUpDown } from 'lucide-react';
import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis, Tooltip, Legend, BarChart, Bar, Cell } from 'recharts';

export default function DatasetDriftInspector({ data, activeDomain, onDomainChange }) {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('ALL'); // 'ALL', 'DRIFTED', 'STABLE'
  const [selectedFeature, setSelectedFeature] = useState('');

  const feature_distributions = data?.feature_distributions || {};
  const feature_breakdown = data?.feature_breakdown || {};
  const featureNames = useMemo(() => Object.keys(feature_distributions), [feature_distributions]);

  const rankingData = useMemo(() => {
    return featureNames.map((feat) => {
      const info = feature_breakdown[feat] || {};
      return {
        name: feat,
        ks: info.ks_stat || 0.0,
        psi: info.psi || 0.0,
        isDrifting: info.is_ks_drift || info.is_psi_drift
      };
    }).sort((a, b) => b.ks - a.ks);
  }, [featureNames, feature_breakdown]);

  // Filter features based on search and status filter
  const filteredFeatures = useMemo(() => {
    return featureNames.filter((feat) => {
      const matchesSearch = feat.toLowerCase().includes(searchQuery.toLowerCase());
      const info = feature_breakdown[feat] || {};
      const isDrifting = info.is_ks_drift || info.is_psi_drift;

      if (!matchesSearch) return false;
      if (statusFilter === 'DRIFTED') return isDrifting;
      if (statusFilter === 'STABLE') return !isDrifting;
      return true;
    });
  }, [featureNames, feature_breakdown, searchQuery, statusFilter]);

  if (!data) return (
    <div className="glass-card p-12 text-center text-slate-400 font-semibold space-y-3">
      <div className="w-8 h-8 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
      <p>Analyzing Offline Dataset Distributions for {activeDomain}...</p>
    </div>
  );

  const {
    domain,
    total_baseline_samples = 0,
    total_drifted_samples = 0,
    drift_detected = false,
    num_drifting_features = 0,
    mean_ks = 0,
    mean_psi = 0,
    mmd = 0,
    wasserstein = 0
  } = data;

  const activeFeatureName = selectedFeature && featureNames.includes(selectedFeature) ? selectedFeature : featureNames[0] || '';
  const activeChartData = feature_distributions[activeFeatureName] || [];
  const activeFeatureBreakdown = feature_breakdown[activeFeatureName] || {};

  return (
    <div className="space-y-6">
      {/* Top Dataset Drift Banner */}
      <div className={`glass-card p-6 border-l-4 ${
        drift_detected ? 'border-l-rose-500 bg-gradient-to-r from-rose-950/30 via-slate-900/60 to-slate-900/40' : 'border-l-emerald-500 bg-gradient-to-r from-emerald-950/30 via-slate-900/60 to-slate-900/40'
      }`}>
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <div className={`p-3.5 rounded-2xl ${
              drift_detected ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'
            }`}>
              {drift_detected ? <AlertTriangle className="w-8 h-8" /> : <CheckCircle className="w-8 h-8" />}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="text-2xl font-black text-white tracking-tight">
                  {domain} Dataset Drift Inspection
                </h2>
                <span className={`px-3 py-1 text-xs font-extrabold rounded-full ${
                  drift_detected
                    ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40 shadow-sm shadow-rose-500/20'
                    : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                }`}>
                  {drift_detected ? 'DISTRIBUTION DRIFT DETECTED' : 'DISTRIBUTION STABLE'}
                </span>
              </div>
              <p className="text-sm text-slate-300 mt-1">
                Comparing <span className="font-mono text-indigo-300 font-semibold">{total_baseline_samples.toLocaleString()}</span> baseline samples against <span className="font-mono text-rose-300 font-semibold">{total_drifted_samples.toLocaleString()}</span> production samples.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4 bg-slate-900/80 p-3.5 rounded-xl border border-slate-800">
            <div className="text-right">
              <span className="text-[11px] font-bold text-slate-400 block uppercase tracking-wider">Drifting Features</span>
              <span className="text-2xl font-black font-mono text-rose-400">
                {num_drifting_features} / {featureNames.length}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Summary Telemetry Metrics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card p-5 border-slate-800 hover:border-indigo-500/40">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-1">Mean KS Statistic</span>
          <div className="text-3xl font-black font-mono text-white">{mean_ks.toFixed(3)}</div>
          <p className="text-xs text-slate-400 mt-1">Kolmogorov-Smirnov distance</p>
        </div>

        <div className="glass-card p-5 border-slate-800 hover:border-amber-500/40">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-1">Mean PSI Score</span>
          <div className="text-3xl font-black font-mono text-amber-300">{mean_psi.toFixed(3)}</div>
          <p className="text-xs text-slate-400 mt-1">Population Stability Index</p>
        </div>

        <div className="glass-card p-5 border-slate-800 hover:border-indigo-500/40">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-1">Multivariate MMD</span>
          <div className="text-3xl font-black font-mono text-indigo-300">{mmd.toFixed(3)}</div>
          <p className="text-xs text-slate-400 mt-1">Maximum Mean Discrepancy</p>
        </div>

        <div className="glass-card p-5 border-slate-800 hover:border-emerald-500/40">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-1">Wasserstein Distance</span>
          <div className="text-3xl font-black font-mono text-emerald-300">{wasserstein.toFixed(3)}</div>
          <p className="text-xs text-slate-400 mt-1">Earth Mover's Distance</p>
        </div>
      </div>

      {/* Dual Analytics Panels */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left: Density plot */}
        <div className="glass-card p-6 border-slate-800 flex flex-col justify-between">
          <div>
            <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4 mb-6">
              <div>
                <h3 className="text-lg font-extrabold text-white flex items-center gap-2">
                  <BarChart2 className="w-5 h-5 text-indigo-400" />
                  Empirical Density Plot Comparison
                </h3>
                <p className="text-xs text-slate-400">Overlapping probability density fraction across value bins</p>
              </div>

              {/* Feature Selector Pills */}
              <div className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-900/90 rounded-xl border border-slate-800 max-w-full">
                <span className="px-2 text-xs font-semibold text-slate-400">Select Feature:</span>
                {featureNames.map((feat) => (
                  <button
                    key={feat}
                    onClick={() => setSelectedFeature(feat)}
                    className={`px-3 py-1.5 text-xs font-bold rounded-lg transition-all ${
                      activeFeatureName === feat
                        ? 'bg-gradient-to-r from-indigo-600 to-indigo-500 text-white shadow-md shadow-indigo-600/30'
                        : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                    }`}
                  >
                    {feat}
                  </button>
                ))}
              </div>
            </div>

            {/* Distribution Chart */}
            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={activeChartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <defs>
                    <linearGradient id="colorBaseline" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#6366f1" stopOpacity={0.6}/>
                      <stop offset="95%" stopColor="#6366f1" stopOpacity={0.05}/>
                    </linearGradient>
                    <linearGradient id="colorDrifted" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.6}/>
                      <stop offset="95%" stopColor="#f43f5e" stopOpacity={0.05}/>
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="bin" stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Feature Bins', position: 'insideBottom', offset: -5, fill: '#64748b', fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', boxShadow: '0 10px 25px -5px rgba(0,0,0,0.5)' }} />
                  <Legend verticalAlign="top" height={36} />
                  <Area type="monotone" dataKey="Baseline" stroke="#6366f1" strokeWidth={2.5} fillOpacity={1} fill="url(#colorBaseline)" />
                  <Area type="monotone" dataKey="Drifted" stroke="#f43f5e" strokeWidth={2.5} fillOpacity={1} fill="url(#colorDrifted)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Selected Feature Telemetry Summary */}
          <div className="mt-4 p-4 bg-slate-900/90 rounded-xl border border-slate-800 flex flex-wrap items-center justify-between gap-4 text-xs font-mono">
            <div>Inspect: <span className="text-indigo-300 font-extrabold">{activeFeatureName}</span></div>
            <div>KS Stat: <span className="text-white font-bold">{(activeFeatureBreakdown.ks_stat || 0).toFixed(4)}</span></div>
            <div>KS p-val: <span className={`font-bold ${(activeFeatureBreakdown.ks_pvalue || 1) < 0.05 ? 'text-rose-400' : 'text-emerald-400'}`}>{(activeFeatureBreakdown.ks_pvalue || 1).toExponential(3)}</span></div>
            <div>PSI: <span className="text-amber-300 font-bold">{(activeFeatureBreakdown.psi || 0).toFixed(4)}</span></div>
            <div>Status: <span className={`px-2 py-0.5 font-sans font-extrabold rounded-full ${
              activeFeatureBreakdown.is_ks_drift || activeFeatureBreakdown.is_psi_drift
                ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
            }`}>
              {activeFeatureBreakdown.is_ks_drift || activeFeatureBreakdown.is_psi_drift ? 'DRIFTED' : 'NORMAL'}
            </span></div>
          </div>
        </div>

        {/* Right: Drift magnitude ranking */}
        <div className="glass-card p-6 border-slate-800 flex flex-col justify-between">
          <div>
            <h3 className="text-lg font-extrabold text-white flex items-center gap-2 mb-6">
              <Layers className="w-5 h-5 text-indigo-400" />
              Feature Drift Magnitude Ranking (D_ks)
            </h3>
            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={rankingData} layout="vertical" margin={{ top: 10, right: 30, left: 30, bottom: 0 }}>
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="name" type="category" stroke="#64748b" tick={{ fontSize: 10 }} width={90} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px' }} />
                  <Bar dataKey="ks" radius={[0, 4, 4, 0]}>
                    {rankingData.map((entry, idx) => (
                      <Cell key={`cell-${idx}`} fill={entry.isDrifting ? '#f43f5e' : '#6366f1'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="mt-4 p-4 bg-slate-900/90 rounded-xl border border-slate-800 text-[11px] text-slate-400 font-sans italic">
            Features are ranked by their Univariate Kolmogorov-Smirnov distance (D_ks) relative to the baseline dataset. Red bars indicate active distribution drift.
          </div>
        </div>
      </div>

      {/* Feature Breakdown Table with Search & Filtering */}
      <div className="glass-card p-6 border-slate-800">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 mb-4">
          <h3 className="text-base font-extrabold text-white">Complete Feature Drift Telemetry Matrix</h3>

          <div className="flex items-center gap-3 w-full sm:w-auto">
            {/* Search Input */}
            <div className="relative flex-1 sm:w-64">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
              <input
                type="text"
                placeholder="Search features..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full bg-slate-900/90 text-xs text-white placeholder-slate-500 pl-9 pr-3 py-1.5 rounded-xl border border-slate-800 focus:outline-none focus:border-indigo-500"
              />
            </div>

            {/* Filter Buttons */}
            <div className="flex items-center p-0.5 bg-slate-900/90 rounded-xl border border-slate-800 text-xs font-bold">
              {['ALL', 'DRIFTED', 'STABLE'].map((st) => (
                <button
                  key={st}
                  onClick={() => setStatusFilter(st)}
                  className={`px-2.5 py-1 text-[11px] rounded-lg transition-all ${
                    statusFilter === st ? 'bg-slate-800 text-indigo-300 border border-slate-700' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {st}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="bg-slate-900/90 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
              <tr>
                <th className="py-3 px-4">Feature Name</th>
                <th className="py-3 px-4">KS Statistic (D_ks)</th>
                <th className="py-3 px-4">KS p-value</th>
                <th className="py-3 px-4">PSI Score</th>
                <th className="py-3 px-4">Classification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {filteredFeatures.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    No features match query "{searchQuery}"
                  </td>
                </tr>
              ) : (
                filteredFeatures.map((feat) => {
                  const info = feature_breakdown[feat] || {};
                  const isDrifting = info.is_ks_drift || info.is_psi_drift;
                  const isSelected = activeFeatureName === feat;
                  return (
                    <tr
                      key={feat}
                      className={`hover:bg-indigo-950/30 cursor-pointer transition-colors ${isSelected ? 'bg-indigo-950/40 border-l-2 border-l-indigo-500' : ''}`}
                      onClick={() => setSelectedFeature(feat)}
                    >
                      <td className="py-3 px-4 font-sans font-bold text-white flex items-center gap-2">
                        {feat}
                        {isSelected && <span className="text-[10px] bg-indigo-500/20 text-indigo-300 px-1.5 py-0.5 rounded">Selected</span>}
                      </td>
                      <td className="py-3 px-4 text-slate-200">{(info.ks_stat || 0).toFixed(4)}</td>
                      <td className={`py-3 px-4 font-bold ${info.ks_pvalue < 0.05 ? 'text-rose-400' : 'text-emerald-400'}`}>
                        {(info.ks_pvalue || 1).toExponential(3)}
                      </td>
                      <td className="py-3 px-4 text-amber-300 font-bold">{(info.psi || 0).toFixed(4)}</td>
                      <td className="py-3 px-4">
                        <span className={`px-2 py-0.5 font-sans text-[11px] font-extrabold rounded-full ${
                          isDrifting ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30' : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        }`}>
                          {isDrifting ? 'DRIFT DETECTED' : 'STABLE'}
                        </span>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
