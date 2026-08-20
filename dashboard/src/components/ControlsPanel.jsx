import React from 'react';
import { Play, Pause, Zap, RefreshCw, AlertTriangle, ShieldCheck, FastForward } from 'lucide-react';

export default function ControlsPanel({
  isStreaming,
  onToggleStream,
  driftSeverity,
  onDriftSeverityChange,
  onStepBatch,
  onInjectDrift,
  eventsProcessed = 0,
  streamSpeed = 1000,
  onStreamSpeedChange
}) {
  return (
    <div className="glass-card p-5 mb-6 border border-indigo-500/20 shadow-xl relative overflow-hidden">
      <div className="flex flex-col lg:flex-row items-center justify-between gap-6">
        {/* Stream Status & Speed Controls */}
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2 bg-slate-900/90 px-3.5 py-2 rounded-xl border border-slate-800">
            <span className={isStreaming ? "live-indicator" : "w-2.5 h-2.5 rounded-full bg-amber-500"} />
            <span className="text-xs font-bold tracking-wide uppercase text-slate-200">
              {isStreaming ? 'LIVE TELEMETRY STREAM' : 'STREAM PAUSED'}
            </span>
          </div>

          <div className="text-xs text-slate-400 font-medium">
            Events Processed: <span className="font-mono text-indigo-400 font-extrabold text-sm">{eventsProcessed.toLocaleString()}</span>
          </div>

          {/* Speed Selector */}
          {onStreamSpeedChange && (
            <div className="flex items-center gap-1 bg-slate-900/90 p-1 rounded-xl border border-slate-800 text-xs">
              <FastForward className="w-3.5 h-3.5 text-slate-400 ml-1.5" />
              {[
                { label: '0.5s', val: 500 },
                { label: '1s', val: 1000 },
                { label: '2s', val: 2000 }
              ].map((sp) => (
                <button
                  key={sp.val}
                  onClick={() => onStreamSpeedChange(sp.val)}
                  className={`px-2 py-1 text-[11px] font-bold rounded-lg transition-all ${
                    streamSpeed === sp.val ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {sp.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Live Drift Severity Slider */}
        <div className="flex items-center gap-3 w-full max-w-xs bg-slate-900/50 p-2.5 rounded-xl border border-slate-800">
          <Zap className={`w-4 h-4 ${driftSeverity > 0 ? 'text-amber-400 animate-bounce' : 'text-slate-500'}`} />
          <div className="flex-1">
            <div className="flex justify-between text-xs font-semibold mb-1">
              <span className="text-slate-400">Drift Severity Multiplier:</span>
              <span className={`font-mono font-bold ${driftSeverity > 0.8 ? 'text-rose-400' : driftSeverity > 0 ? 'text-amber-400' : 'text-emerald-400'}`}>
                {driftSeverity.toFixed(2)}x
              </span>
            </div>
            <input
              type="range"
              min="0.0"
              max="2.0"
              step="0.1"
              value={driftSeverity}
              onChange={(e) => onDriftSeverityChange(parseFloat(e.target.value))}
              className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
            />
          </div>
        </div>

        {/* Action Buttons */}
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={onToggleStream}
            className={`flex items-center gap-2 px-4 py-2 text-xs font-bold rounded-xl transition-all shadow-md ${
              isStreaming
                ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 hover:bg-amber-500/30'
                : 'bg-gradient-to-r from-emerald-600 to-emerald-500 text-white hover:from-emerald-500 hover:to-emerald-400 shadow-emerald-600/20'
            }`}
          >
            {isStreaming ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isStreaming ? 'Pause Stream' : 'Start Live Stream'}</span>
          </button>

          <button
            onClick={() => onStepBatch(100)}
            className="flex items-center gap-2 px-3.5 py-2 bg-slate-800 text-slate-200 text-xs font-bold rounded-xl border border-slate-700 hover:bg-slate-700 hover:text-white transition-all shadow-sm"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Step +100</span>
          </button>

          <button
            onClick={() => onInjectDrift(1.2)}
            className="flex items-center gap-2 px-3.5 py-2 bg-rose-500/20 text-rose-300 text-xs font-bold rounded-xl border border-rose-500/40 hover:bg-rose-500/30 transition-all shadow-sm"
          >
            <AlertTriangle className="w-3.5 h-3.5" />
            <span>Inject Spike Shift</span>
          </button>

          <button
            onClick={() => onInjectDrift(0.0)}
            className="flex items-center gap-2 px-3 py-2 bg-slate-800/80 text-emerald-400 text-xs font-bold rounded-xl border border-slate-700 hover:bg-slate-700 transition-all"
            title="Reset Drift Severity to 0.0"
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>Reset</span>
          </button>
        </div>
      </div>
    </div>
  );
}
