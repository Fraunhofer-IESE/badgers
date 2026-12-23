# Badgers: bad data generators

[badgers](https://github.com/Fraunhofer-IESE/badgers) is a python library for generating bad data (more precisely to augment existing data with data quality deficits such as outliers, missing values, noise, etc.). It is based upon a simple API and provides a set of generators object that can generate data quality deficits from existing data.

A word of caution: badgers is still in an early development stage. The core structure of the package and the `generate(X, **params)` signature — generators and selectors take the input data `X` only and return a single generated object — are not expected to change, but some API details (like attribute names) are likely to change. Target-like data (class labels, signals used for selection) lives inside `X` as dedicated columns (or graph attributes / modality-native values for other data types).


The full documentation is hosted here: [https://fraunhofer-iese.github.io/badgers/](https://fraunhofer-iese.github.io/badgers/).

For a quick-start, you can install `badgers` with pip:

```bash
pip install badgers
```

Import badgers as any other library and start using it:

```python
from numpy.random import default_rng
from sklearn.datasets import make_blobs
from scipy.stats import norm
from badgers.generators.tabular_data.noise import AdditiveNoiseGenerator

X, _ = make_blobs()
trf = AdditiveNoiseGenerator(random_generator=default_rng(0))

Xt = trf.generate(X, distribution=norm(scale=0.5))
```

More examples are available in the [tutorials](https://fraunhofer-iese.github.io/badgers/tutorials/tabular-data/Imbalance/) section.

The API documentation is also available in the [API](https://fraunhofer-iese.github.io/badgers/reference/badgers/) section.

Interested developers will find relevant information in the [CONTRIBUTING.md](CONTRIBUTING.md) page.

## Label noise (supervised-target corruption)

The noise family also covers **label noise**: corrupting the supervised target column (a class column living inside `X`, designated by its column position) instead of the features. Two generators implement the canonical noisy-labels models — symmetric label noise (one global flip rate) and class-conditional label noise (a per-class flip rate). In both cases a flipped target value is replaced by a uniformly chosen *other* class value; feature columns are untouched; the flipped rows are reported by `get_noise_labels()` / `get_deficit_labels()`.

```python
import numpy as np
from numpy.random import default_rng
from sklearn.datasets import make_blobs
from badgers.generators.tabular_data.noise import (
    ClassConditionalLabelNoiseGenerator,
    SymmetricLabelNoiseGenerator,
)

X, y = make_blobs(centers=5)
X = np.column_stack([X, y])  # the class column is the LAST column of X
target_column = X.shape[1] - 1

# symmetric: flip 20 % of the target values to a random other class
Xt = SymmetricLabelNoiseGenerator(random_generator=default_rng(0)).generate(
    X.copy(), target_column=target_column, flip_rate=0.2
)

# class-conditional: flip 40 % of class 0's rows, 10 % of class 1's, others never
Xt = ClassConditionalLabelNoiseGenerator(random_generator=default_rng(0)).generate(
    X.copy(), target_column=target_column, flip_rates={0: 0.4, 1: 0.1}
)
``` 
