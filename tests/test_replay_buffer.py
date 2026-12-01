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

def test_empty_buffer_has_zero_length():
    buffer = ReplayBuffer(capacity=10)

    assert len(buffer) == 0


@pytest.mark.parametrize("capacity", [0, -1])
def test_invalid_capacity_raises(capacity):
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=capacity)


# ---------------------------------------------------------------------------
# Adding and capacity / eviction
# ---------------------------------------------------------------------------

def test_add_increases_length():
    buffer = ReplayBuffer(capacity=10)

    for i in range(5):
        buffer.add(*make_transition(i))

    assert len(buffer) == 5


def test_length_never_exceeds_capacity():
    buffer = ReplayBuffer(capacity=3)

    for i in range(10):
        buffer.add(*make_transition(i))

    assert len(buffer) == 3


def test_oldest_transitions_are_evicted():
    buffer = ReplayBuffer(capacity=3, seed=0)

    for i in range(5):
        buffer.add(*make_transition(i))

    states, _, _, _, _ = buffer.sample(3)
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

    states, actions, rewards, next_states, dones = buffer.sample(8)

    assert states.shape == (8, state_size)
    assert actions.shape == (8,)
    assert rewards.shape == (8,)
    assert next_states.shape == (8, state_size)
    assert dones.shape == (8,)

    assert states.dtype == np.float32
    assert actions.dtype == np.int64
    assert rewards.dtype == np.float32
    assert next_states.dtype == np.float32
    assert dones.dtype == np.float32


def test_sample_returns_consistent_transitions():
    buffer = ReplayBuffer(capacity=50, seed=1)

    for i in range(30):
        buffer.add(*make_transition(i, action=i % 4, reward=float(i * 10)))

    states, actions, rewards, next_states, dones = buffer.sample(16)

    assert np.array_equal(next_states, states + 1.0)

    for s, a, r in zip(states, actions, rewards):
        value = int(s[0])
        assert a == value % 4
        assert r == pytest.approx(value * 10)


# ---------------------------------------------------------------------------
# Sampling: error handling
# ---------------------------------------------------------------------------

def test_sample_more_than_available_raises():
    buffer = ReplayBuffer(capacity=10)

    for i in range(3):
        buffer.add(*make_transition(i))

    with pytest.raises(ValueError):
        buffer.sample(4)


def test_sample_from_empty_buffer_raises():
    buffer = ReplayBuffer(capacity=10)

    with pytest.raises(ValueError):
        buffer.sample(1)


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

    states, _, _, _, _ = buffer.sample(10)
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

    s1, a1, r1, ns1, d1 = buffer1.sample(10)
    s2, a2, r2, ns2, d2 = buffer2.sample(10)

    assert np.array_equal(s1, s2)
    assert np.array_equal(a1, a2)
    assert np.array_equal(r1, r2)
    assert np.array_equal(ns1, ns2)
    assert np.array_equal(d1, d2)


def test_different_seeds_produce_different_samples():
    buffer1 = ReplayBuffer(capacity=50, seed=1)
    buffer2 = ReplayBuffer(capacity=50, seed=2)

    for i in range(50):
        buffer1.add(*make_transition(i))
        buffer2.add(*make_transition(i))

    s1, _, _, _, _ = buffer1.sample(20)
    s2, _, _, _, _ = buffer2.sample(20)

    assert not np.array_equal(s1, s2)


def test_buffer_rng_independent_of_global_random():
    import random

    buffer1 = ReplayBuffer(capacity=50, seed=7)
    for i in range(30):
        buffer1.add(*make_transition(i))

    random.seed(999)
    s1, _, _, _, _ = buffer1.sample(10)

    buffer2 = ReplayBuffer(capacity=50, seed=7)
    for i in range(30):
        buffer2.add(*make_transition(i))

    random.seed(0)
    s2, _, _, _, _ = buffer2.sample(10)

    assert np.array_equal(s1, s2)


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

    states, _, _, next_states, _ = buffer.sample(1)

    assert np.array_equal(states[0], np.zeros(256, dtype=np.float32))
    assert np.array_equal(next_states[0], np.ones(256, dtype=np.float32))


def test_add_casts_fields_to_expected_types():
    buffer = ReplayBuffer(capacity=10, seed=0)

    buffer.add([0.0] * 4, np.int64(2), 5, [1.0] * 4, 1)

    states, actions, rewards, next_states, dones = buffer.sample(1)

    assert states.dtype == np.float32
    assert actions[0] == 2
    assert rewards[0] == pytest.approx(5.0)
    assert dones[0] == pytest.approx(1.0)
