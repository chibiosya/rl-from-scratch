ACTION_DELTA = {
    "UP"   : (-1,  0),
    "RIGHT": ( 0, +1),
    "DOWN" : (+1,  0),
    "LEFT" : ( 0, -1),
    "STAY" : ( 0, 0),
}

ACTIONS = list(ACTION_DELTA.keys())

class GridWorld:

    def __init__(self):
        self.size = 5
        self.target = (4,3)
        self.forbidden = {(2,2),(2,3),(3,3),(4,2),(4,4)}
        self.r_boundary = -1
        self.r_forbidden = -1
        self.r_target = 1
        self.r_other = 0
        self.states = [(i,j)
                       for i in range(1, self.size+1)
                       for j in range(1, self.size+1)]
        self._index = {s: idx for idx, s in enumerate(self.states)}

    def state_to_index(self, s):
        return self._index[s]

    def index_to_state(self, idx):
        return self.states[idx]

    def _in_grid(self, cand):
        i, j = cand
        return 1 <= i <= self.size and 1 <= j <= self.size
    
    def dynamics(self, s, a):
        if s == self.target:
            return self.target, self.r_target
        
        di, dj = ACTION_DELTA[a]
        cand = (s[0]+di, s[1]+dj)

        if not self._in_grid(cand):
            return s, self.r_boundary
        
        s_next = cand
        if s_next == self.target:
            r = self.r_target
        elif s_next in self.forbidden:
            r = self.r_forbidden
        else:
            r = self.r_other

        return s_next, r