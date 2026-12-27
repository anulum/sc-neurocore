<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 04: Compute With Very Long Random Vectors

Hyperdimensional computing writes a symbol as a random vector of, say, 10,000 bits. Two such vectors agree in
about half of their bits; an agreement far from one half does not happen by chance. Three simple
operations then suffice to build records, sets and sequences from symbols and to take them apart again.

| Operation | On bits | What it is for |
|-----------|---------|----------------|
| bind | XOR | joins two vectors into a third that resembles neither; doing it again with one gives the other |
| bundle | majority in each bit | makes one vector that resembles each of several |
| permute | cyclic shift | marks a position; shifting back undoes it |

The examples build on one another; run them in order. All need `sc_neurocore.hdc`, the last one also the
Rust engine.

## 1. Symbols

`HDCEncoder` draws the vectors. `item` returns the vector of a name and always the same one for the same name:

```python
import numpy as np
from sc_neurocore.hdc import HDCEncoder

encoder = HDCEncoder(dim=10_000, seed=1)


def similarity(a, b):
    """Share of the bits in which two vectors agree."""
    return 1 - np.mean(a ^ b)


a, b, c = (encoder.item(name) for name in "abc")
bound = encoder.bind(a, b)
bundled = encoder.bundle([a, b, c])
print(f"a and b:              {similarity(a, b):.2f}")
print(f"a and a bound to b:   {similarity(a, bound):.2f}")
print(f"b and bound, unbound: {similarity(b, encoder.bind(bound, a)):.2f}")
print(f"a and the bundle:     {similarity(a, bundled):.2f}")
print(f"a and a shifted:      {similarity(a, encoder.permute(a, 1)):.2f}")
```

```text
a and b:              0.49
a and a bound to b:   0.49
b and bound, unbound: 1.00
a and the bundle:     0.74
a and a shifted:      0.50
```

With an even number of vectors a bundle has ties. By default a tied bit becomes 0;
`HDCEncoder(tie_policy="random")` decides them by chance, which keeps ones and zeros in balance.

## 2. Records

A record binds each value to the name of its field and bundles the pairs. Unbinding a field gives a noisy copy of
its value, and `AssociativeMemory` finds the vector it comes from:

```python
from sc_neurocore.hdc import AssociativeMemory

countries = {
    "France": ("Paris", "euro"), "Japan": ("Tokyo", "yen"), "Mexico": ("Mexico City", "peso"),
}
country, capital, money = (encoder.item(field) for field in ("country", "capital", "money"))

names, records = AssociativeMemory(), AssociativeMemory()
for name, (city, coin) in countries.items():
    for word in (name, city, coin):
        names.store(word, encoder.item(word))
    records.store(name, encoder.bundle([
        encoder.bind(country, encoder.item(name)),
        encoder.bind(capital, encoder.item(city)),
        encoder.bind(money, encoder.item(coin)),
    ]))

found = records.query(encoder.bind(country, encoder.item("France")))
print("record that has France as its country:", found)
print("its capital:", names.query(encoder.bind(records.memory[found], capital)))
```

```text
record that has France as its country: France
its capital: Paris
```

Two steps are needed: first find the record, then ask it. With all records bundled into one vector the
question for the capital of France cannot be answered, because every capital is bound to the same field.

Two records can also be compared as a whole. What is to Mexico as the yen is to Japan?

```python
between = encoder.bind(records.memory["Japan"], records.memory["Mexico"])
print(names.query(encoder.bind(between, encoder.item("yen"))))
```

```text
peso
```

`query` always returns the nearest entry, even for a random vector. Look at the similarity as well when an answer
may be missing.

## 3. How much fits into one bundle?

The more vectors a bundle holds, the less it resembles each of them. For an odd number `n` the agreement is `1/2 +
C(n-1, (n-1)/2) / 2^n`, which is close to `1/2 + 0.4 / sqrt(n)`. Strangers agree in one half, give or take a few
times `0.5 / sqrt(dim)`:

```python
import math

symbols = np.stack([encoder.item(f"symbol {number}") for number in range(2000)])
for n in (3, 11, 101, 301, 1001):
    agreement = 1 - np.mean(symbols ^ encoder.bundle(list(symbols[:n])), axis=1)
    formula = 0.5 + math.comb(n - 1, (n - 1) // 2) / 2**n
    best = np.argsort(-agreement)[:n]
    print(f"{n:4} vectors: agreement {agreement[:n].mean():.3f}, by the formula {formula:.3f}, "
          f"{np.mean(best < n):.0%} of the best {n} belong to it")
```

```text
   3 vectors: agreement 0.751, by the formula 0.750, 100% of the best 3 belong to it
  11 vectors: agreement 0.623, by the formula 0.623, 100% of the best 11 belong to it
 101 vectors: agreement 0.540, by the formula 0.540, 100% of the best 101 belong to it
 301 vectors: agreement 0.524, by the formula 0.523, 97% of the best 301 belong to it
1001 vectors: agreement 0.513, by the formula 0.513, 90% of the best 1001 belong to it
```

Up to a hundred vectors are told apart from the others without a mistake here. Beyond that errors come in
slowly. Longer vectors hold more: the number grows in proportion to the length.

## 4. Sequences

Shift each vector by its position, bundle, and shift back to ask what stood there:

```python
words = ["the", "cat", "sat", "on", "it"]
memory = AssociativeMemory()
for word in words:
    memory.store(word, encoder.item(word))

sentence = encoder.bundle(
    [encoder.permute(encoder.item(word), position) for position, word in enumerate(words)]
)
print([memory.query(encoder.permute(sentence, -position)) for position in range(len(words))])
```

```text
['the', 'cat', 'sat', 'on', 'it']
```

## 5. Numbers

Random vectors know no order. `encode_level` gives a number one of several levels whose vectors change step by
step, so that close numbers get similar vectors:

```python
levels = [encoder.encode_level(value, low=0.0, high=10.0, levels=11) for value in (2, 3, 6, 10)]
print([f"{similarity(levels[0], level):.2f}" for level in levels])
```

```text
['1.00', '0.95', '0.80', '0.60']
```

With such vectors `CentroidHDClassifier` learns classes from examples: one bundle for each class, and the nearest
one wins.

## 6. With the Rust engine

`HDCVector` in the package `sc_neurocore_engine` has the same operations on packed words of 64 bits. Its vectors
are drawn by another generator, so they differ from those of the encoder:

```python
from sc_neurocore_engine import HDCVector

x, y, z = (HDCVector(10_000, seed=seed) for seed in (1, 2, 3))
print(f"x and y:          {x.similarity(y):.2f}")
print(f"y and unbound:    {y.similarity((x * y) * x):.2f}")
print(f"x and the bundle: {x.similarity(HDCVector.bundle([x, y, z])):.2f}")
print(f"shifted and back: {x.similarity(x.permute(3).permute(10_000 - 3)):.2f}")
```

```text
x and y:          0.50
y and unbound:    1.00
x and the bundle: 0.75
shifted and back: 1.00
```

The repository holds no record that compares its speed with that of NumPy.

## Further reading

- [Hyperdimensional computing](../api/hdc.md) lists the parameters, and the [contract](../api/hdc_contract.md) says
  exactly how ties, shifts and seeds behave.
- P. Kanerva: Hyperdimensional computing: an introduction to computing in distributed representation with
  high-dimensional random vectors. Cognitive Computation 1, 139–159, 2009.
- P. Kanerva: What we mean when we say "What's the dollar of Mexico?". AAAI Fall Symposium 2010.
