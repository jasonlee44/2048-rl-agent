import numpy as np
import pytest

from replay.replay_buffer import ReplayBuffer


def make_transition(value, action=0, reward=0.0, done=False, state_size=256):
    state = np.full(state_size, value, dtype=np.float32)
    next_state = np.full(state_size, value + 1, dtype=np.float32)

    return state, action, reward, next_state, done


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("capacity", [0, -1])
def test_invalid_capacity_raises(capacity):
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=capacity)


# ---------------------------------------------------------------------------
# Adding and capacity / eviction
# ---------------------------------------------------------------------------

def test_length_never_exceeds_capacity():
    buffer = ReplayBuffer(capacity=3)

    for i in range(10):
        buffer.add(*make_transition(i))

    assert len(buffer) == 3


def test_oldest_transitions_are_evicted():
    buffer = ReplayBuffer(capacity=3, seed=0)

    for i in range(5):
        buffer.add(*make_transition(i))

    states, _, _, _, _, _ = buffer.sample(3)
    remaining = {int(s[0]) for s in states}

    assert remaining == {2, 3, 4}


# ---------------------------------------------------------------------------
# Sampling: shapes, dtypes, and ordering
# ---------------------------------------------------------------------------

def test_sample_shapes_and_dtypes():
    state_size = 256
    buffer = ReplayBuffer(capacity=50)

    for i in range(20):
        buffer.add(*make_transition(i, action=i % 4, reward=float(i), done=bool(i % 2)))

    states, actions, rewards, next_states, dones, next_masks = buffer.sample(8)

    assert states.shape == (8, state_size)
    assert actions.shape == (8,)
    assert rewards.shape == (8,)
    assert next_states.shape == (8, state_size)
    assert dones.shape == (8,)
    assert next_masks.shape == (8, 4)

    assert states.dtype == np.float32
    assert actions.dtype == np.int64
    assert rewards.dtype == np.float32
    assert next_states.dtype == np.float32
    assert dones.dtype == np.float32
    assert next_masks.dtype == np.float32


def test_sample_returns_consistent_transitions():
    buffer = ReplayBuffer(capacity=50, seed=1)

    for i in range(30):
        buffer.add(*make_transition(i, action=i % 4, reward=float(i * 10)))

    states, actions, rewards, next_states, dones, _ = buffer.sample(16)

    assert np.array_equal(next_states, states + 1.0)

    for s, a, r in zip(states, actions, rewards):
        value = int(s[0])
        assert a == value % 4
        assert r == pytest.approx(value * 10)


# ---------------------------------------------------------------------------
# Next-state action masks
# ---------------------------------------------------------------------------

def test_next_mask_defaults_to_all_valid():
    buffer = ReplayBuffer(capacity=10, seed=0)

    for i in range(5):
        buffer.add(*make_transition(i))  # no next_mask provided

    _, _, _, _, _, next_masks = buffer.sample(5)

    assert np.array_equal(next_masks, np.ones((5, 4), dtype=np.float32))


def test_next_mask_is_stored_and_returned():
    buffer = ReplayBuffer(capacity=10, seed=0)

    mask = np.array([True, False, True, False])
    state, action, reward, next_state, done = make_transition(0)
    buffer.add(state, action, reward, next_state, done, next_mask=mask)

    _, _, _, _, _, next_masks = buffer.sample(1)

    assert np.array_equal(next_masks[0], np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32))


# ---------------------------------------------------------------------------
# Sampling: error handling
# ---------------------------------------------------------------------------

def test_sample_more_than_available_raises():
    buffer = ReplayBuffer(capacity=10)

    for i in range(3):
        buffer.add(*make_transition(i))

    with pytest.raises(ValueError):
        buffer.sample(4)


@pytest.mark.parametrize("batch_size", [0, -5])
def test_sample_invalid_batch_size_raises(batch_size):
    buffer = ReplayBuffer(capacity=10)

    for i in range(5):
        buffer.add(*make_transition(i))

    with pytest.raises(ValueError):
        buffer.sample(batch_size)


def test_sample_without_replacement_has_unique_transitions():
    buffer = ReplayBuffer(capacity=10, seed=0)

    for i in range(10):
        buffer.add(*make_transition(i))

    states, _, _, _, _, _ = buffer.sample(10)
    values = [int(s[0]) for s in states]

    assert sorted(values) == list(range(10))


# ---------------------------------------------------------------------------
# Reproducibility and RNG isolation
# ---------------------------------------------------------------------------

def test_sampling_is_reproducible_with_same_seed():
    buffer1 = ReplayBuffer(capacity=50, seed=42)
    buffer2 = ReplayBuffer(capacity=50, seed=42)

    for i in range(30):
        buffer1.add(*make_transition(i))
        buffer2.add(*make_transition(i))

    s1, a1, r1, ns1, d1, m1 = buffer1.sample(10)
    s2, a2, r2, ns2, d2, m2 = buffer2.sample(10)

    assert np.array_equal(s1, s2)
    assert np.array_equal(a1, a2)
    assert np.array_equal(r1, r2)
    assert np.array_equal(ns1, ns2)
    assert np.array_equal(d1, d2)
    assert np.array_equal(m1, m2)


# ---------------------------------------------------------------------------
# Stored-state integrity
# ---------------------------------------------------------------------------

def test_add_copies_state_so_later_mutation_is_safe():
    buffer = ReplayBuffer(capacity=10, seed=0)

    state = np.zeros(256, dtype=np.float32)
    next_state = np.ones(256, dtype=np.float32)

    buffer.add(state, 0, 0.0, next_state, False)

    state[:] = 123.0
    next_state[:] = 456.0

    states, _, _, next_states, _, _ = buffer.sample(1)

    assert np.array_equal(states[0], np.zeros(256, dtype=np.float32))
    assert np.array_equal(next_states[0], np.ones(256, dtype=np.float32))
