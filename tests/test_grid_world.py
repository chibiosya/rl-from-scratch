import pytest
from envs.grid_world import GridWorld

@pytest.fixture
def gw():
    return GridWorld()

@pytest.mark.parametrize("s, a, expected", [
    # boundary collisions (4 corners)
    ((1, 1), "UP",    ((1, 1), -1)),
    ((1, 1), "LEFT",  ((1, 1), -1)),
    ((5, 5), "DOWN",  ((5, 5), -1)),
    ((5, 5), "RIGHT", ((5, 5), -1)),
    # target is a normal cell: STAY keeps it (+1), other actions leave
    ((4, 3), "STAY",  ((4, 3),  1)),  # stay
    ((4, 3), "DOWN",  ((5, 3),  0)),  # normal
    ((4, 3), "UP",    ((3, 3), -1)),  # forbidden
    ((4, 3), "LEFT",  ((4, 2), -1)),  # forbidden
    ((4, 3), "RIGHT", ((4, 4), -1)),  # forbidden
    # forbidden is non-absorbing: the agent can escape
    ((4, 2), "RIGHT", ((4, 3), 1)),   # forbidden -> target
    ((2, 2), "UP",    ((1, 2), 0)),   # forbidden -> normal (reward is determined by the next state)
    ((2, 2), "STAY",  ((2, 2), -1)),  # staying in forbidden incurs a penalty
    # entering a forbidden cell
    ((1, 2), "DOWN",  ((2, 2), -1)),
    # normal move
    ((1, 1), "RIGHT", ((1, 2), 0)),
    ((1, 1), "DOWN",  ((2, 1), 0)),
    ((1, 1), "STAY",  ((1, 1), 0)),
])
def test_dynamics(gw, s, a, expected):
    assert gw.dynamics(s, a) == expected


@pytest.mark.parametrize("cell, inside", [
    ((1, 1), True),
    ((5, 5), True),
    ((0, 1), False),
    ((1, 0), False),
    ((6, 3), False),
    ((3, 6), False),
])
def test_in_grid(gw, cell, inside):
    assert gw._in_grid(cell) is inside

def test_state_space(gw):
    assert len(gw.states) == 25
    assert len(set(gw.states)) == 25            # no duplicates
    for idx, s in enumerate(gw.states):
        assert gw.state_to_index(s) == idx
        assert gw.index_to_state(idx) == s
        i, j = s
        assert idx == (i - 1) * gw.size + (j - 1)   # matches the index formula in the README