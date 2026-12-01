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


# This suite only covers behavior that is unique to PER (prioritization,
# importance-sampling weights, index bookkeeping) plus a thin sanity check of
# its separate circular storage. Generic buffer plumbing (capacity validation,
# batch-size errors, seeding, state-copy safety) is already covered by
# test_replay_buffer.py.


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [{"alpha": -0.1}, {"beta": -1.0}])
def test_invalid_hyperparameters_raise(kwargs):
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(capacity=10, **kwargs)


def test_oldest_transitions_are_evicted():
    buffer = PrioritizedReplayBuffer(capacity=3, seed=0)

    fill(buffer, 5)

    states, *_ = buffer.sample(64)
    remaining = {int(s[0]) for s in states}

    assert remaining.issubset({2, 3, 4})


# ---------------------------------------------------------------------------
# Sampling outputs
# ---------------------------------------------------------------------------

def test_sample_shapes_and_dtypes():
    state_size = 256
    buffer = PrioritizedReplayBuffer(capacity=50, seed=0)

    fill(buffer, 20, action=1, reward=2.0, done=True)

    states, actions, rewards, next_states, dones, next_masks, weights, indices = buffer.sample(8)

    assert states.shape == (8, state_size)
    assert actions.shape == (8,)
    assert rewards.shape == (8,)
    assert next_states.shape == (8, state_size)
    assert dones.shape == (8,)
    assert next_masks.shape == (8, 4)
    assert weights.shape == (8,)
    assert indices.shape == (8,)

    assert states.dtype == np.float32
    assert actions.dtype == np.int64
    assert rewards.dtype == np.float32
    assert next_states.dtype == np.float32
    assert dones.dtype == np.float32
    assert next_masks.dtype == np.float32
    assert weights.dtype == np.float32
    assert indices.dtype == np.int64


def test_returned_indices_match_sampled_transitions():
    buffer = PrioritizedReplayBuffer(capacity=50, seed=3)

    fill(buffer, 30)

    states, _, _, _, _, _, _, indices = buffer.sample(16)

    for state, idx in zip(states, indices):
        assert int(state[0]) == int(idx)


def test_next_mask_is_stored_and_returned():
    buffer = PrioritizedReplayBuffer(capacity=10, seed=0)

    mask = np.array([True, False, True, False])
    state, action, reward, next_state, done = make_transition(0)
    buffer.add(state, action, reward, next_state, done, next_mask=mask)

    _, _, _, _, _, next_masks, _, _ = buffer.sample(1)

    assert np.array_equal(next_masks[0], np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32))


def test_sampling_with_replacement_allows_batch_larger_than_buffer():
    buffer = PrioritizedReplayBuffer(capacity=10, seed=0)

    fill(buffer, 3)

    states, *_ = buffer.sample(20)

    # with replacement, a 20-sample batch from 3 transitions is valid
    assert states.shape[0] == 20


# ---------------------------------------------------------------------------
# Prioritization behavior
# ---------------------------------------------------------------------------

def test_new_experience_gets_max_priority():
    buffer = PrioritizedReplayBuffer(capacity=10, seed=0)

    fill(buffer, 5)

    buffer.update_priorities([0], [100.0])

    buffer.add(*make_transition(99))
    new_index = 5

    assert buffer.priorities[new_index] == pytest.approx(buffer.max_priority)
    assert buffer.priorities[new_index] >= 100.0


def test_alpha_zero_is_uniform():
    buffer = PrioritizedReplayBuffer(capacity=5, alpha=0.0, seed=0)

    fill(buffer, 5)
    buffer.update_priorities(np.arange(5), [1.0, 1.0, 1.0, 1.0, 1000.0])

    *_, indices = buffer.sample(10000)
    counts = np.bincount(indices, minlength=5)

    # alpha = 0 collapses all priorities to 1, so sampling stays uniform even
    # with one lopsided priority
    assert counts.min() > 1500
    assert counts.max() < 2500


def test_high_priority_is_sampled_more_often():
    buffer = PrioritizedReplayBuffer(capacity=5, alpha=1.0, seed=0)

    fill(buffer, 5)

    buffer.update_priorities(np.arange(5), [1.0, 1.0, 1.0, 1.0, 1000.0])

    *_, indices = buffer.sample(10000)
    counts = np.bincount(indices, minlength=5)

    assert counts[4] == counts.max()
    assert counts[4] > 9000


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

    _, _, _, _, _, _, weights, _ = buffer.sample(64)

    assert weights.max() == pytest.approx(1.0)
    assert np.all(weights > 0.0)
    assert np.all(weights <= 1.0)


def test_lower_priority_transitions_get_higher_weights():
    buffer = PrioritizedReplayBuffer(capacity=4, alpha=1.0, beta=1.0, seed=2)

    fill(buffer, 4)
    priorities = np.array([1.0, 2.0, 3.0, 4.0])
    buffer.update_priorities(np.arange(4), priorities)

    _, _, _, _, _, _, weights, indices = buffer.sample(4000)

    weight_by_index = {}
    for w, idx in zip(weights, indices):
        weight_by_index[int(idx)] = float(w)

    assert set(weight_by_index) == {0, 1, 2, 3}
    assert weight_by_index[0] > weight_by_index[1] > weight_by_index[2] > weight_by_index[3]


def test_sample_accepts_beta_override():
    buffer = PrioritizedReplayBuffer(capacity=10, alpha=1.0, beta=0.4, seed=0)

    fill(buffer, 10)
    buffer.update_priorities(np.arange(10), np.linspace(0.1, 5.0, 10))

    # beta = 0 passed explicitly overrides the stored beta -> unit weights
    _, _, _, _, _, _, weights, _ = buffer.sample(64, beta=0.0)

    assert np.allclose(weights, 1.0)


# ---------------------------------------------------------------------------
# Reproducibility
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
