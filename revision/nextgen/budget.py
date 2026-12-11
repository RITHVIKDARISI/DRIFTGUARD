"""Deterministic integer-work admission; no CPU or latency guarantee."""
from dataclasses import dataclass, field

@dataclass
class WorkBudget:
    capacity: int
    spent: int = 0
    reservations: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity<0 or self.spent or self.reservations or self.events:
            raise ValueError('start with an empty nonnegative integer budget')

    @property
    def remaining(self):
        return self.capacity-self.spent-sum(self.reservations.values())

    def reserve(self, key, bound):
        if key in self.reservations or type(bound) is not int or bound<0:
            raise ValueError('unique reservation and nonnegative integer bound required')
        if bound>self.remaining:
            self.events.append(('denied',key,bound,0,self.remaining)); return False
        self.reservations[key]=bound
        self.events.append(('reserve',key,bound,0,self.remaining));return True

    def settle(self, key, actual, failed=False):
        bound=self.reservations[key]
        if type(actual) is not int or not 0<=actual<=bound:
            raise ValueError('work outside verified reservation; retain charge and stop')
        del self.reservations[key]
        self.spent+=actual
        self.events.append(('failed' if failed else 'settle',key,bound,actual,self.remaining))
        assert self.remaining>=0

    def charge_failed_bound(self,key):
        self.settle(key,self.reservations[key],failed=True)

    def audit(self):
        reserved={}; spent=0
        for kind,key,bound,actual,remaining in self.events:
            if kind=='reserve':
                assert key not in reserved and bound<=self.capacity-spent-sum(reserved.values())
                reserved[key]=bound
            elif kind=='denied':
                assert bound>self.capacity-spent-sum(reserved.values())
            else:
                assert reserved.pop(key)==bound and 0<=actual<=bound
                spent+=actual
            assert remaining==self.capacity-spent-sum(reserved.values()) and remaining>=0
        assert spent==self.spent and reserved==self.reservations
        return spent
