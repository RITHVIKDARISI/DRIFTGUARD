import React, { useState } from 'react';
import { DollarSign, ShieldCheck, AlertOctagon, ArrowUpRight, CheckCircle2, Sliders, TrendingUp } from 'lucide-react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, Legend } from 'recharts';

export default function BusinessDashboard({ data }) {
  if (!data) return (
    <div className="glass-card p-12 text-center text-slate-400 font-semibold space-y-3">
      <div className="w-8 h-8 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
      <p>Loading Business Risk & Economic Model...</p>
    </div>
  );

  const {
    risk_level = 'LOW',
    pdri_score = 0.5,
    recommended_action = 'MONITOR',
    should_mitigate = false,
    intervention_cost: baseInterventionCost = 1500,
    expected_cost_miss: baseExpectedCostMiss = 12000,
    net_economic_benefit: baseNetBenefit = 10500,
    reasoning = 'Operating within normal thresholds.'
  } = data;

  // Interactive Economic Sliders State
  const [costMiss, setCostMiss] = useState(25000); // C_miss default $25k
  const [costAlert, setCostAlert] = useState(2500); // C_alert default $2.5k

  // Recalculated values based on interactive sliders
  const calculatedExpectedLoss = pdri_score * costMiss;
  const calculatedShouldMitigate = calculatedExpectedLoss > costAlert;
  const calculatedNetBenefit = calculatedShouldMitigate ? calculatedExpectedLoss - costAlert : 0;
  const roiMultiple = costAlert > 0 ? (calculatedExpectedLoss / costAlert) : 1.0;

  // Generate Break-Even Chart Data across varying PDRI scores (0.0 to 1.0)
  const breakEvenChartData = Array.from({ length: 11 }, (_, i) => {
    const p = i * 0.1;
    const loss = p * costMiss;
    return {
      pdri: (p * 100).toFixed(0) + '%',
      pdriRaw: p,
      unmitigatedLoss: loss,
      interventionCost: costAlert
    };
  });

  return (
    <div className="space-y-6">
      {/* Executive Risk Banner */}
      <div className={`glass-card p-6 border-l-4 ${
        calculatedShouldMitigate
          ? 'border-l-rose-500 bg-gradient-to-r from-rose-950/30 via-slate-900/60 to-slate-900/40'
          : 'border-l-emerald-500 bg-gradient-to-r from-emerald-950/30 via-slate-900/60 to-slate-900/40'
      }`}>
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <div className={`p-3.5 rounded-2xl ${
              calculatedShouldMitigate ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'
            }`}>
              {calculatedShouldMitigate ? <AlertOctagon className="w-8 h-8" /> : <ShieldCheck className="w-8 h-8" />}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="text-xl font-extrabold text-white">
                  Economic Recommendation: {calculatedShouldMitigate ? 'TRIGGER AUTOMATED RETRAINING' : 'CONTINUE MONITORING'}
                </h2>
                <span className={`px-2.5 py-0.5 text-xs font-extrabold rounded-full ${
                  risk_level === 'HIGH' ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30' :
                  risk_level === 'MEDIUM' ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30' :
                  'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                }`}>
                  RISK: {risk_level} (PDRI: {(pdri_score * 100).toFixed(1)}%)
                </span>
              </div>
              <p className="text-sm text-slate-300 mt-1">{reasoning}</p>
            </div>
          </div>

          <div className="text-right bg-slate-900/80 p-3.5 rounded-xl border border-slate-800">
            <span className="text-[11px] font-bold text-slate-400 block uppercase tracking-wider">Net Economic Savings</span>
            <span className="text-2xl font-black font-mono text-emerald-400">
              ${calculatedNetBenefit.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
            </span>
          </div>
        </div>
      </div>

      {/* Interactive Economic Parameter Controls */}
      <div className="glass-card p-6 border-indigo-500/30 space-y-4">
        <div className="flex items-center gap-2 text-indigo-300">
          <Sliders className="w-5 h-5" />
          <h3 className="text-base font-extrabold text-white">Interactive Business Economic Cost Model Simulator</h3>
        </div>
        <p className="text-xs text-slate-400">Adjust operational parameters to evaluate the financial threshold for automated drift mitigation.</p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-2">
          {/* Slider 1: Cost of Miss */}
          <div className="bg-slate-900/90 p-4 rounded-xl border border-slate-800 space-y-2">
            <div className="flex justify-between text-xs font-bold">
              <span className="text-slate-300">Unmitigated Failure Cost (C_miss):</span>
              <span className="font-mono text-rose-400 font-black text-sm">${costMiss.toLocaleString()}</span>
            </div>
            <input
              type="range"
              min="1000"
              max="100000"
              step="1000"
              value={costMiss}
              onChange={(e) => setCostMiss(parseFloat(e.target.value))}
              className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-rose-500"
            />
            <div className="flex justify-between text-[10px] text-slate-500 font-mono">
              <span>$1,000</span>
              <span>$50,000</span>
              <span>$100,000</span>
            </div>
          </div>

          {/* Slider 2: Cost of Alert */}
          <div className="bg-slate-900/90 p-4 rounded-xl border border-slate-800 space-y-2">
            <div className="flex justify-between text-xs font-bold">
              <span className="text-slate-300">Retraining / Action Cost (C_alert):</span>
              <span className="font-mono text-indigo-300 font-black text-sm">${costAlert.toLocaleString()}</span>
            </div>
            <input
              type="range"
              min="100"
              max="10000"
              step="100"
              value={costAlert}
              onChange={(e) => setCostAlert(parseFloat(e.target.value))}
              className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
            />
            <div className="flex justify-between text-[10px] text-slate-500 font-mono">
              <span>$100</span>
              <span>$5,000</span>
              <span>$10,000</span>
            </div>
          </div>
        </div>
      </div>

      {/* Economic Metric Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Estimated Unmitigated Loss */}
        <div className="glass-card p-6 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Expected Failure Cost (PDRI x C_miss)</span>
            <DollarSign className="w-5 h-5 text-rose-400" />
          </div>
          <div className="text-3xl font-black font-mono text-rose-400">
            ${calculatedExpectedLoss.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
          <p className="text-xs text-slate-400 mt-2">Expected financial risk if no action is taken</p>
        </div>

        {/* Action Intervention Cost */}
        <div className="glass-card p-6 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Intervention Cost (C_alert)</span>
            <DollarSign className="w-5 h-5 text-indigo-400" />
          </div>
          <div className="text-3xl font-black font-mono text-indigo-300">
            ${costAlert.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
          <p className="text-xs text-slate-400 mt-2">Compute & deployment cost for retraining</p>
        </div>

        {/* ROI Ratio */}
        <div className="glass-card p-6 border-slate-800">
          <div className="flex items-center justify-between text-slate-400 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Mitigation ROI Multiple</span>
            <ArrowUpRight className="w-5 h-5 text-emerald-400" />
          </div>
          <div className="text-3xl font-black font-mono text-emerald-300">
            {roiMultiple.toFixed(1)}x
          </div>
          <p className="text-xs text-slate-400 mt-2">Financial value preserved per dollar spent</p>
        </div>
      </div>

      {/* Break-Even Curve Visualization */}
      <div className="glass-card p-6 border-slate-800">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-base font-extrabold text-white flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-emerald-400" />
              Economic Break-Even Decision Curve
            </h3>
            <p className="text-xs text-slate-400">Comparison of expected unmitigated drift loss vs fixed retraining cost across PDRI scores</p>
          </div>
          <div className="text-xs font-mono text-indigo-300 bg-indigo-950/60 px-3 py-1 rounded-lg border border-indigo-500/30">
            Current PDRI: {(pdri_score * 100).toFixed(0)}%
          </div>
        </div>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={breakEvenChartData} margin={{ top: 10, right: 30, left: 10, bottom: 0 }}>
              <XAxis dataKey="pdri" stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Composite PDRI Risk Score', position: 'insideBottom', offset: -5, fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Cost ($ USD)', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px' }} formatter={(val) => `$${Number(val).toLocaleString()}`} />
              <Legend verticalAlign="top" height={36} />
              <Line type="monotone" dataKey="unmitigatedLoss" name="Expected Failure Loss (PDRI x C_miss)" stroke="#f43f5e" strokeWidth={3} dot={{ r: 4 }} />
              <Line type="monotone" dataKey="interventionCost" name="Retraining Cost (C_alert)" stroke="#6366f1" strokeWidth={2.5} strokeDasharray="5 5" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Decision Criteria Formula Explainer */}
      <div className="glass-card p-6 border-slate-800 space-y-3">
        <h3 className="text-base font-extrabold text-white flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-indigo-400" />
          Optimal Cost-Aware Decision Theorem
        </h3>
        <div className="p-4 bg-slate-900/90 rounded-xl font-mono text-xs text-slate-300 border border-slate-800 space-y-1">
          <div className="text-indigo-300 font-bold">Rule: Trigger Action IF (PDRI x C_miss) &gt; C_alert</div>
          <div>Evaluation: (${calculatedExpectedLoss.toFixed(2)}) &gt; (${costAlert.toFixed(2)})</div>
          <div className={`font-bold pt-1 ${calculatedShouldMitigate ? 'text-rose-400' : 'text-emerald-400'}`}>
            Outcome: {calculatedShouldMitigate ? 'MITIGATION RECOMMENDED (SAVINGS AVAILABLE)' : 'NO ACTION REQUIRED (COST EXCEEDS BENEFIT)'}
          </div>
        </div>
      </div>
    </div>
  );
}
