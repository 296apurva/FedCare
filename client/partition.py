import random

def split_into_clients(items, n_clients=5, seed=42):
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    return [items[i::n_clients] for i in range(n_clients)]
