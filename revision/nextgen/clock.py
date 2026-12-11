"""Per-record information clock. Offline evaluation truth is a separate concern."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ObservationClock:
    feature_time: np.ndarray
    label_time: np.ndarray

    def __post_init__(self):
        f=np.asarray(self.feature_time,float).copy(); l=np.asarray(self.label_time,float).copy()
        if f.ndim!=1 or f.shape!=l.shape or not np.isfinite(f).all() or np.isnan(l).any() or (l<f).any():
            raise ValueError('aligned finite feature times and valid label arrival times required')
        f.flags.writeable=False;l.flags.writeable=False
        object.__setattr__(self,'feature_time',f);object.__setattr__(self,'label_time',l)

    def observed(self,t):
        return np.flatnonzero(self.feature_time<=t)

    def arrived(self,t):
        return np.flatnonzero((self.feature_time<=t)&np.isfinite(self.label_time)&(self.label_time<=t))

    def reward_release(self,ids):
        ids=np.asarray(ids)
        if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in 'iu' or (ids<0).any() or (ids>=len(self.label_time)).any():
            raise ValueError('nonempty valid record IDs required')
        return float(self.label_time[ids].max())

    def training_view(self,x,y,t):
        if len(x)!=len(self.feature_time) or len(y)!=len(self.feature_time):
            raise ValueError('data and clock must align')
        ids=self.arrived(t)
        return ids,np.asarray(x)[ids].copy(),np.asarray(y)[ids].copy()
