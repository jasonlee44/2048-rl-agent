import numpy as np
import pytest

from replay.prioritized_replay import PrioritizedReplayBuffer


def make_transition(value, action=0, reward=0.0, done=False, state_size=256):
    state = np.full(state_size, value, dtype=np.float32)
    next_state = np.full(state_size, value + 1, dtype=np.float32)

    return state, action, reward, next_state, done


def fill(buffer, n, **kwargs):
    for i in range(n):
        buffer.add(*make_transition(i, **kwargs))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_empty_buffer_has_zero_length():
    buffer = PrioritizedReplayBuffer(capacity=10)

    assert len(buffer) == 0


@pytest.mark.parametrize("capacity", [0, -1])
def test_invalid_capacity_raises(capacity):
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(capacity=capacity)


@pytest.mark.parametrize("kwargs", [{"alpha": -0.1}, {"beta": -1.0}])
def test_invalid_hyperparameters_raise(kwargs):
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(capacity=10, **kwargs)


# ---------------------------------------------------------------------------
# Capacity / eviction
# ---------------------------------------------------------------------------

def test_length_never_exceeds_capacity():
    buffer = PrioritizedReplayBuffer(capacity=3)

    fill(buffer, 10)

    assert len(buffer) == 3


def test_oldest_transitions_are_evicted():
    buffer = PrioritizedReplayBuffer(capacity=3, seed=0)

    fill(buffer, 5)

    states, *_ = buffer.sample(64)
    remaining = {int(s[0]) for s in states}

    assert remaining.issubset({2, 3, 4})


# ---------------------------------------------------------------------------
# Sampling: shapes, dtypes, outputs
# ---------------------------------------------------------------------------

def test_sample_shapes_and_dtypes():
    state_size = 256
    buffer = PrioritizedReplayBuffer(capacity=50, seed=0)

    fill(buffer, 20, action=1, reward=2.0, done=True)

    states, actions, rewards, next_states, dones, weights, indices = buffer.sample(8)

    assert states.shape == (8, state_size)
    assert actions.shape == (8,)
    assert rewards.shape == (8,)
    assert next_states.shape == (8, state_size)
    assert dones.shape == (8,)
    assert weights.shape == (8,)
    assert indices.shape == (8,)

    assert states.dtype == np.float32
    assert actions.dtype == np.int64
    assert rewards.dtype == np.float32
    assert next_states.dtype == np.float32
    assert dones.dtype == np.float32
    assert weights.dtype == np.float32
    assert indices.dtype == np.int64


def test_returned_indices_match_sampled_transitions():
    buffer = PrioritizedReplayBuffer(capacity=50, seed=3)

    fill(buffer, 30)

    states, _, _, _, _, _, indices = buffer.sample(16)

    for state, idx in zip(states, indices):
        assert int(state[0]) == int(idx)


def test_sample_consistency_across_fields():
    buffer = PrioritizedReplayBuffer(capacity=50, seed=5)

    for i in range(30):
        buffer.add(*make_transition(i, action=i % 4, reward=float(i * 10)))

    states, actions, rewards, next_states, dones, _, _ = buffer.sample(16)

    assert np.array_equal(next_states, states + 1.0)

    for s, a, r in zip(states, actions, rewards):
        value = int(s[0])
        assert a == value % 4
        assert r == pytest.approx(value * 10)


# ---------------------------------------------------------------------------
# Sampling: error handling
# ---------------------------------------------------------------------------

def test_sample_from_empty_buffer_raises():
    buffer = PrioritizedReplayBuffer(capacity=10)

    with pytest.raises(ValueError):
        buffer.sample(1)


@pytest.mark.parametrize("batch_size", [0, -4])
def test_sample_invalid_batch_size_raises(batch_size):
    buffer = PrioritizedReplayBuffer(capacity=10)

    fill(buffer, 5)

    with pytest.raises(ValueError):
        buffer.sample(batch_size)


def test_sampling_with_replacement_allows_batch_larger_than_buffer():
    buffer = PrioritizedReplayBuffer(capacity=10, seed=0)

    fill(buffer, 3)

    states, *_ = buffer.sample(20)

    # with replacement, a 20-sample batch from 3 transitions is valid
    assert states.shape[0] == 20


# ---------------------------------------------------------------------------
# New experiences get max priority
# ---------------------------------------------------------------------------

def test_new_experience_gets_max_priority():
    buffer = PrioritizedReplayBuffer(capacity=10, seed=0)

    fill(buffer, 5)

    buffer.update_priorities([0], [100.0])

    buffer.add(*make_transition(99))
    new_index = 5

    assert buffer.priorities[new_index] == pytest.approx(buffer.max_priority)
    assert buffer.priorities[new_index] >= 100.0


# ---------------------------------------------------------------------------
# Prioritization behavior
# ---------------------------------------------------------------------------

def test_alpha_zero_is_uniform():
    buffer = PrioritizedReplayBuffer(capacity=5, alpha=0.0, seed=0)

    fill(buffer, 5)
    buffer.update_priorities(np.arange(5), [1.0, 1.0, 1.0, 1.0, 1000.0])

    _, _, _, _, _, _, indices = buffer.sample(10000)
    counts = np.bincount(indices, minlength=5)

    assert counts.min() > 1500
    assert counts.max() < 2500


def test_high_priority_is_sampled_more_often():
    buffer = PrioritizedReplayBuffer(capacity=5, alpha=1.0, seed=0)

    fill(buffer, 5)

    buffer.update_priorities(np.arange(5), [1.0, 1.0, 1.0, 1.0, 1000.0])

    _, _, _, _, _, _, indices = buffer.sample(10000)
    counts = np.bincount(indices, minlength=5)

    assert counts[4] == counts.max()
    assert counts[4] > 9000


def test_update_priorities_shifts_distribution():
    buffer = PrioritizedReplayBuffer(capacity=4, alpha=1.0, seed=1)

    fill(buffer, 4)

    _, _, _, _, _, _, before = buffer.sample(4000)
    before_counts = np.bincount(before, minlength=4)
    assert before_counts.max() - before_counts.min() < 600

    buffer.update_priorities(np.arange(4), [50.0, 0.01, 0.01, 0.01])

    _, _, _, _, _, _, after = buffer.sample(4000)
    after_counts = np.bincount(after, minlength=4)

    assert after_counts[0] > after_counts[1]
    assert after_counts[0] > after_counts[2]
    assert after_counts[0] > after_counts[3]


def test_update_priorities_shape_mismatch_raises():
    buffer = PrioritizedReplayBuffer(capacity=10)

    fill(buffer, 5)

    with pytest.raises(ValueError):
        buffer.update_priorities([0, 1], [1.0])


# ---------------------------------------------------------------------------
# Importance-sampling weights
# ---------------------------------------------------------------------------

def test_weights_are_normalized_to_max_one():
    buffer = PrioritizedReplayBuffer(capacity=10, alpha=1.0, beta=1.0, seed=0)

    fill(buffer, 10)
    buffer.update_priorities(np.arange(10), np.linspace(0.1, 5.0, 10))

    _, _, _, _, _, weights, _ = buffer.sample(64)

    assert weights.max() == pytest.approx(1.0)
    assert np.all(weights > 0.0)
    assert np.all(weights <= 1.0)


def test_lower_priority_transitions_get_higher_weights():
    buffer = PrioritizedReplayBuffer(capacity=4, alpha=1.0, beta=1.0, seed=2)

    fill(buffer, 4)
    priorities = np.array([1.0, 2.0, 3.0, 4.0])
    buffer.update_priorities(np.arange(4), priorities)

    _, _, _, _, _, weights, indices = buffer.sample(4000)

    weight_by_index = {}
    for w, idx in zip(weights, indices):
        weight_by_index[int(idx)] = float(w)

    assert set(weight_by_index) == {0, 1, 2, 3}
    assert weight_by_index[0] > weight_by_index[1] > weight_by_index[2] > weight_by_index[3]


def test_beta_zero_gives_unit_weights():
    buffer = PrioritizedReplayBuffer(capacity=10, alpha=1.0, beta=0.0, seed=0)

    fill(buffer, 10)
    buffer.update_priorities(np.arange(10), np.linspace(0.1, 5.0, 10))

    _, _, _, _, _, weights, _ = buffer.sample(64)

    assert np.allclose(weights, 1.0)


def test_sample_accepts_beta_override():
    buffer = PrioritizedReplayBuffer(capacity=10, alpha=1.0, beta=0.4, seed=0)

    fill(buffer, 10)
    buffer.update_priorities(np.arange(10), np.linspace(0.1, 5.0, 10))

    _, _, _, _, _, weights, _ = buffer.sample(64, beta=0.0)

    assert np.allclose(weights, 1.0)


# ---------------------------------------------------------------------------
# Reproducibility and stored-state integrity
# ---------------------------------------------------------------------------

def test_sampling_is_reproducible_with_same_seed():
    buffer1 = PrioritizedReplayBuffer(capacity=50, alpha=1.0, seed=42)
    buffer2 = PrioritizedReplayBuffer(capacity=50, alpha=1.0, seed=42)

    for buf in (buffer1, buffer2):
        fill(buf, 30)
        buf.update_priorities(np.arange(30), np.linspace(0.1, 3.0, 30))

    out1 = buffer1.sample(16)
    out2 = buffer2.sample(16)

    for a, b in zip(out1, out2):
        assert np.array_equal(a, b)


def test_different_seeds_produce_different_samples():
    buffer1 = PrioritizedReplayBuffer(capacity=50, seed=1)
    buffer2 = PrioritizedReplayBuffer(capacity=50, seed=2)

    for buf in (buffer1, buffer2):
        fill(buf, 50)

    idx1 = buffer1.sample(20)[-1]
    idx2 = buffer2.sample(20)[-1]

    assert not np.array_equal(idx1, idx2)


def test_add_copies_state_so_later_mutation_is_safe():
    buffer = PrioritizedReplayBuffer(capacity=10, seed=0)

    state = np.zeros(256, dtype=np.float32)
    next_state = np.ones(256, dtype=np.float32)

    buffer.add(state, 0, 0.0, next_state, False)

    state[:] = 123.0
    next_state[:] = 456.0

    states, _, _, next_states, _, _, _ = buffer.sample(1)

    assert np.array_equal(states[0], np.zeros(256, dtype=np.float32))
    assert np.array_equal(next_states[0], np.ones(256, dtype=np.float32))
