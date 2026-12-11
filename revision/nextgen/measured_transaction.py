"""Measured CPU transaction primitive; estimates are not hardware upper bounds.
Keep the incumbent when work fails or misses its deadline, charge all actual work,
and retain explicit observed overrun evidence. No hard-cap guarantee.
"""
from dataclasses import dataclass, asdict
import copy,time

@dataclass(frozen=True)
class Event:
    key:str
    stage:str
    bound_ns:int
    actual_cpu_ns:int
    wall_ns:int
    outcome:str
    remaining_ns:int
    overshoot_ns:int
    estimate_overrun_ns:int
    mandatory:bool
    deadline_ns:int|None
    error:str|None=None

class MeasuredBudget:
    def __init__(self,capacity_ns,cpu=time.process_time_ns,wall=time.perf_counter_ns):
        if not isinstance(capacity_ns,int) or capacity_ns<0:raise ValueError('invalid capacity')
        self.capacity_ns=capacity_ns;self.cpu=cpu;self.wall=wall;self.spent=0;self.events=[];self.keys=set();self.start_cpu=cpu();self.start_wall=wall();self.closed=False
    @property
    def remaining(self):return self.capacity_ns-self.spent
    def perform(self,key,stage,bound_ns,fn,*,mandatory=False,deadline_ns=None):
        """Call with side-effect-free candidate factory for optional updates.
        Deadline is an absolute wall clock timestamp; a late result is not admitted.
        Rejected admission incurs measured decision overhead. Mandatory tasks always
        run and log observed overshoot. No time estimate is assumed safe.
        """
        if self.closed or key in self.keys or not isinstance(bound_ns,int) or bound_ns<0:raise ValueError('invalid event')
        start=self.cpu();w0=self.wall();self.keys.add(key);old=self.remaining;result=None;err=None
        if not mandatory and (bound_ns>old or (deadline_ns is not None and w0>=deadline_ns)):
            outcome='denied_budget' if bound_ns>old else 'denied_deadline'
        else:
            try:result=fn();outcome='committed'
            except Exception as ex:err=f'{type(ex).__name__}: {ex}';outcome='failed'
            if outcome=='committed' and deadline_ns is not None and self.wall()>deadline_ns:
                outcome='late';result=None
        actual=self.cpu()-start;wall=self.wall()-w0
        if actual<0 or wall<0:raise RuntimeError('nonmonotonic clock')
        self.spent+=actual
        # An optional action exceeding its reservation or exhausting total budget is
        # not committed even when its result is available. Actual work is never clipped.
        if not mandatory and outcome=='committed' and (actual>bound_ns or self.remaining<0):outcome='overrun';result=None
        ev=Event(key,stage,bound_ns,actual,wall,outcome,self.remaining,max(0,-self.remaining),max(0,actual-bound_ns) if not outcome.startswith('denied') else 0,mandatory,deadline_ns,err);self.events.append(ev)
        return result,ev
    def transact(self,key,model,bound_ns,fit,*,deadline_ns=None):
        # Clone cost is part of measured candidate work, protecting incumbent from
        # mutation on exceptions, deadline miss or observed budget overrun.
        def attempt():
            candidate=copy.deepcopy(model);updated=fit(candidate)
            return candidate if updated is None else updated
        result,ev=self.perform(key,'adaptation',bound_ns,attempt,deadline_ns=deadline_ns)
        return (result if ev.outcome=='committed' else model),ev
    def close(self):
        if self.closed:raise ValueError('already closed')
        total=self.cpu()-self.start_cpu;wall=self.wall()-self.start_wall;residual=total-self.spent
        if residual<0:raise RuntimeError('event sum exceeds total CPU')
        self.spent+=residual;self.closed=True
        remaining=self.capacity_ns;seen=set()
        for e in self.events:
            assert e.key not in seen;seen.add(e.key);remaining-=e.actual_cpu_ns
            assert e.remaining_ns==remaining and e.overshoot_ns==max(0,-remaining)
            if e.outcome=='committed' and not e.mandatory:assert e.actual_cpu_ns<=e.bound_ns and remaining>=0
        assert remaining-residual==self.remaining and total==self.spent
        return dict(capacity_ns=self.capacity_ns,measured_total_cpu_ns=total,measured_wall_ns=wall,unattributed_cpu_ns=residual,remaining_ns=self.remaining,observed_overrun_ns=max(0,-self.remaining),events=[asdict(e) for e in self.events],hard_guarantee=False)
