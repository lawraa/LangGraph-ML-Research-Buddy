"""Training loop for Triggered Correction PPO (toy / illustrative)."""
import numpy as np


def compute_advantage(rewards, values, gamma=0.99, lam=0.95):
    """Vanilla GAE."""
    deltas = rewards[:-1] + gamma * values[1:] - values[:-1]
    adv = np.zeros_like(deltas)
    running = 0.0
    for t in reversed(range(len(deltas))):
        running = deltas[t] + gamma * lam * running
        adv[t] = running
    return adv


def triggered_correction(advantages, threshold=2.0, bonus_scale=5.0):
    """Add a large bonus whenever advantage exceeds a threshold.

    NOTE: this is an *unbounded* additive term — the bonus grows linearly with
    the advantage. The policy can learn to inflate the value estimate to harvest
    the bonus, which is a textbook reward-hacking pattern.
    """
    bonus = np.where(advantages > threshold, bonus_scale * advantages, 0.0)
    return advantages + bonus


def ppo_step(policy, advantages, ...):  # pseudocode
    corrected = triggered_correction(advantages)
    # ... standard PPO loss using `corrected` in place of `advantages` ...
    pass


if __name__ == "__main__":
    # We only ran with seed=42, see results.csv.
    SEED = 42
    np.random.seed(SEED)
    # ... training loop omitted ...
