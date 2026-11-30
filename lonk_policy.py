"""TinyNN policy extracted from DynamicMF."""

import numpy as np

INPUT_SIZE = 32
HIDDEN_SIZE = 16
OUTPUT_SIZE = 6  # Must match len(Lonk.ACTIONS)
LEARNING_RATE = 0.01
TD_GAMMA = 0.9          # discount on future value
ENTROPY_BONUS = 0.01    # keeps exploration alive
CRITIC_WEIGHT = 0.5


class TinyNN:
    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, output_size=OUTPUT_SIZE):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros(output_size)
        # Critic head: estimates the value of a state, so actions are judged
        # by how much better than expected they turned out (advantage)
        self.Wv = np.random.randn(hidden_size) * 0.1
        self.bv = 0.0
        self.td_scale = 0.1  # running mean |TD error|, normalises step size
        self.updates = 0
        self.last_hidden = None
        self.last_output = None

    def value(self, x):
        x = np.asarray(x, dtype=float)
        hidden = np.maximum(0, np.dot(x, self.W1) + self.b1)
        return float(np.dot(hidden, self.Wv) + self.bv)

    def forward(self, x):
        if isinstance(x, list):
            x = np.array(x)
        hidden = np.maximum(0, np.dot(x, self.W1) + self.b1)
        output = np.dot(hidden, self.W2) + self.b2
        self.last_hidden = hidden
        self.last_output = output
        return hidden, output

    def backward(self, x, action, reward, next_x=None):
        """One-step actor-critic update (TD advantage policy gradient)."""
        if isinstance(x, list):
            x = np.array(x)
        hidden, output = self.forward(x)

        exp_output = np.exp(output - np.max(output))
        probs = exp_output / np.sum(exp_output)

        # TD error: did this turn out better or worse than the critic expected?
        v = float(np.dot(hidden, self.Wv) + self.bv)
        v_next = self.value(next_x) if next_x is not None else 0.0
        td = reward + TD_GAMMA * v_next - v
        self.td_scale = 0.99 * self.td_scale + 0.01 * abs(td)
        adv = float(np.clip(td / max(self.td_scale, 0.05), -3.0, 3.0))

        # Actor: raise log-prob of the action in proportion to its advantage,
        # plus an entropy bonus so the policy doesn't collapse
        onehot = np.zeros(self.output_size)
        onehot[action] = 1.0
        d_logits = adv * (probs - onehot)
        entropy = -np.sum(probs * np.log(probs + 1e-9))
        d_logits += ENTROPY_BONUS * probs * (np.log(probs + 1e-9) + entropy)

        # Critic: move V(s) toward the bootstrapped target
        d_v = -adv

        d_hidden = np.dot(d_logits, self.W2.T) + CRITIC_WEIGHT * d_v * self.Wv
        d_hidden[hidden <= 0] = 0

        self.W2 -= LEARNING_RATE * np.outer(hidden, d_logits)
        self.b2 -= LEARNING_RATE * d_logits
        self.Wv -= LEARNING_RATE * CRITIC_WEIGHT * d_v * hidden
        self.bv -= LEARNING_RATE * CRITIC_WEIGHT * d_v
        self.W1 -= LEARNING_RATE * np.outer(x, d_hidden)
        self.b1 -= LEARNING_RATE * d_hidden
        self.updates += 1

    def to_dict(self):
        # FIX: Proper serialization of weights
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "Wv": self.Wv.tolist(),
            "bv": float(self.bv),
            "td_scale": float(self.td_scale),
            "updates": int(self.updates)
        }

    @classmethod
    def from_dict(cls, data):
        nn = cls(
            input_size=data["input_size"],
            hidden_size=data["hidden_size"],
            output_size=data["output_size"]
        )
        nn.W1 = np.array(data["W1"])
        nn.b1 = np.array(data["b1"])
        nn.W2 = np.array(data["W2"])
        nn.b2 = np.array(data["b2"])
        # Older saves have no critic; keep the fresh one
        if "Wv" in data:
            nn.Wv = np.array(data["Wv"])
            nn.bv = data.get("bv", 0.0)
            nn.td_scale = data.get("td_scale", 0.1)
            nn.updates = data.get("updates", 0)
        return nn

    def choose_action(self, state):
        _, output = self.forward(state)
        probs = np.exp(output - np.max(output))
        probs = probs / np.sum(probs)
        return np.random.choice(self.output_size, p=probs)

# ============================================================
# EXPERIENCE BUFFER (FIXED: JSON serializable)
# ============================================================
