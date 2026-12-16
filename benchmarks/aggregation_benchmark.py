"""Compare majority vote with Dawid-Skene under noisy and adversarial annotators.

    python benchmarks/aggregation_benchmark.py
"""

import random
import statistics

from labelforge.aggregate import dawid_skene, majority_vote

LABELS = ["a", "b", "c"]
SCENARIOS = {
    "all competent": {"e": 0.95, "g": 0.85, "o": 0.80, "n": 0.75},
    "two spammers": {"e": 0.95, "g": 0.85, "o": 0.75, "s1": 0.34, "s2": 0.34},
    "one adversary": {"e": 0.90, "g": 0.85, "o": 0.80, "adv": 0.05},
}


def run(skill, seed, n=300, overlap=3):
    rng = random.Random(seed)
    truth = {i: rng.choice(LABELS) for i in range(n)}
    votes = {}
    for i, t in truth.items():
        votes[i] = {a: (t if rng.random() < skill[a] else rng.choice([l for l in LABELS if l != t]))
                    for a in rng.sample(list(skill), overlap)}
    mv, ds = majority_vote(votes), dawid_skene(votes, LABELS)
    return (sum(mv[i]["label"] == t for i, t in truth.items()) / n,
            sum(ds["labels"][i] == t for i, t in truth.items()) / n)


if __name__ == "__main__":
    print(f"{'scenario':<16}{'majority':>10}{'dawid-skene':>14}")
    for name, skill in SCENARIOS.items():
        r = [run(skill, s) for s in range(20)]
        print(f"{name:<16}{statistics.mean(x for x, _ in r):>10.3f}{statistics.mean(y for _, y in r):>14.3f}")
