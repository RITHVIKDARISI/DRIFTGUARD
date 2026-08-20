import React from 'react';
import { Landmark, AlertOctagon, Stethoscope, Car, ArrowRight, ShieldCheck, Database, Cpu, Activity, Award } from 'lucide-react';

export default function DomainSelectionHub({ onSelectDomain }) {
  const domains = [
    {
      id: 'Finance',
      name: 'Finance & Risk Telemetry',
      icon: Landmark,
      color: 'indigo',
      gradient: 'from-indigo-900/60 via-slate-900 to-indigo-950/40',
      borderColor: 'border-indigo-500/40',
      badgeColor: 'bg-indigo-500/20 text-indigo-300 border-indigo-500/30',
      description: 'Real-time monitoring of credit risk scoring, market volatility shifts, and automated loan underwriting feature distributions.',
      features: ['Volatility Shift', 'Return Density', 'Bid-Ask Spread', 'Order Imbalance', 'Depth Ratio', 'Trade Frequency'],
      sampleCount: '3,000 Baseline / 3,000 Production',
      status: 'HIGH DRIFT'
    },
    {
      id: 'Fraud',
      name: 'Fraud & Cyber Anomaly Detection',
      icon: AlertOctagon,
      color: 'rose',
      gradient: 'from-rose-900/60 via-slate-900 to-rose-950/40',
      borderColor: 'border-rose-500/40',
      badgeColor: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
      description: 'Sub-second detection of credit card fraud anomalies, identity theft feature shifts, and transaction velocity variations.',
      features: ['Tx Amount', 'Geo Distance', 'Velocity 1h', 'Failed PIN Tries', 'Device Change', 'Risk Rating'],
      sampleCount: '3,000 Baseline / 3,000 Production',
      status: 'HIGH DRIFT'
    },
    {
      id: 'Healthcare',
      name: 'Healthcare & Patient Vitals',
      icon: Stethoscope,
      color: 'emerald',
      gradient: 'from-emerald-900/60 via-slate-900 to-emerald-950/40',
      borderColor: 'border-emerald-500/40',
      badgeColor: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
      description: 'Continuous predictive validation for ICU vital signs, EHR clinical prediction models, and sepsis early warning systems.',
      features: ['Heart Rate', 'Systolic BP', 'Oxygen Saturation', 'WBC Count', 'Lactate Level', 'Temperature'],
      sampleCount: '3,000 Baseline / 3,000 Production',
      status: 'MODERATE DRIFT'
    },
    {
      id: 'Transportation',
      name: 'Autonomous Transportation & Logistics',
      icon: Car,
      color: 'amber',
      gradient: 'from-amber-900/60 via-slate-900 to-amber-950/40',
      borderColor: 'border-amber-500/40',
      badgeColor: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
      description: 'High-frequency telemetry drift analysis for autonomous vehicle LIDAR/radar sensors, fleet route optimization, and traffic density.',
      features: ['LIDAR Range', 'Radar Velocity', 'Steering Angle', 'Brake Pressure', 'Ambient Light', 'GPS Latency'],
      sampleCount: '3,000 Baseline / 3,000 Production',
      status: 'STABLE'
    },
    {
      id: 'Custom',
      name: 'Custom 4/7 Drift Sandbox',
      icon: Cpu,
      color: 'purple',
      gradient: 'from-purple-900/60 via-slate-900 to-purple-950/40',
      borderColor: 'border-purple-500/40',
      badgeColor: 'bg-purple-500/20 text-purple-300 border-purple-500/30',
      description: 'A custom sandbox dataset with 7 features where exactly 4 features (f1, f2, f3, f4) are injected with statistical drift, and 3 features (f5, f6, f7) remain stable.',
      features: ['f1 (Drifted)', 'f2 (Drifted)', 'f3 (Drifted)', 'f4 (Drifted)', 'f5 (Stable)', 'f6 (Stable)', 'f7 (Stable)'],
      sampleCount: '2,000 Baseline / 2,000 Production',
      status: '4 / 7 DRIFTED'
    }
  ];

  return (
    <div className="space-y-8 py-4">
      {/* Hero Welcome Banner */}
      <div className="glass-card p-8 bg-gradient-to-r from-indigo-950/60 via-slate-900/90 to-emerald-950/40 border border-indigo-500/30 shadow-2xl relative overflow-hidden">
        <div className="max-w-3xl space-y-3">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 text-xs font-bold uppercase tracking-wider">
            <Cpu className="w-3.5 h-3.5" />
            <span>Step 1: Domain-First Selection Hub</span>
          </div>

          <h1 className="text-3xl sm:text-4xl font-black text-white tracking-tight">
            Select an Industry Domain to Launch Workspace
          </h1>

          <p className="text-sm text-slate-300 leading-relaxed">
            DriftGuard v2.0 isolates telemetry pipelines by domain. Select a target domain below to inspect baseline vs. production distributions, monitor real-time streaming drift vector metrics, simulate economic risk ROI, and evaluate research benchmarks.
          </p>
        </div>
      </div>

      {/* Domain Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {domains.map((d) => {
          const Icon = d.icon;
          return (
            <div
              key={d.id}
              onClick={() => onSelectDomain(d.id)}
              className={`glass-card p-6 bg-gradient-to-b ${d.gradient} border ${d.borderColor} hover:border-indigo-400/60 hover:shadow-2xl hover:shadow-indigo-500/20 transition-all cursor-pointer group flex flex-col justify-between space-y-5`}
            >
              <div>
                {/* Header Row */}
                <div className="flex items-center justify-between gap-4 mb-3">
                  <div className="flex items-center gap-3">
                    <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 text-white group-hover:scale-110 transition-transform shadow-md">
                      <Icon className="w-6 h-6 text-indigo-400" />
                    </div>
                    <div>
                      <h3 className="text-lg font-black text-white group-hover:text-indigo-300 transition-colors">
                        {d.name}
                      </h3>
                      <span className="text-xs font-mono text-slate-400">{d.sampleCount}</span>
                    </div>
                  </div>

                  <span className={`px-2.5 py-1 text-[11px] font-black uppercase rounded-full border ${d.badgeColor}`}>
                    {d.status}
                  </span>
                </div>

                <p className="text-xs text-slate-300 leading-relaxed mb-4">
                  {d.description}
                </p>

                {/* Features Tags */}
                <div>
                  <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block mb-2">Tracked Domain Features:</span>
                  <div className="flex flex-wrap gap-1.5">
                    {d.features.map((f) => (
                      <span key={f} className="px-2 py-0.5 text-[10px] font-mono font-semibold rounded-md bg-slate-900/80 text-slate-300 border border-slate-800">
                        {f}
                      </span>
                    ))}
                  </div>
                </div>
              </div>

              {/* Bottom Action Button */}
              <div className="pt-4 border-t border-slate-800/80 flex items-center justify-between">
                <span className="text-xs font-bold text-slate-400 group-hover:text-white transition-colors">
                  Launch {d.id} Workspace
                </span>
                <div className="p-2 rounded-xl bg-indigo-600 group-hover:bg-indigo-500 text-white shadow-md shadow-indigo-600/30 transition-all flex items-center gap-1 text-xs font-bold">
                  <span>Enter</span>
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
