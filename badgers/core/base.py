import abc


class GeneratorMixin:

    @abc.abstractmethod
    def generate(self, X, **params):
        """

        :param X: the input
        :param params: optional parameters
        :return: Xt
        """
        pass

    def get_deficit_labels(self):
        """Uniform access to the deficit labels of the LAST ``generate()`` call.

        Consuming code can call this on any generator that records labels,
        without depending on the family's getter name. The labels are the
        family-consistent ones: the same object the family getter returns
        (e.g. a per-row boolean array for outliers, noise, drift and
        imbalance; a per-cell boolean mask for missing values).

        :return: the labels of the last generated output (family-specific).
        :raises RuntimeError: if the generator has not run yet or does not
            record labels (families without label recording raise with a
            clear message instead of returning stale or empty labels).
        """
        for name in (
            "get_outliers_labels",
            "get_noise_labels",
            "get_drift_labels",
            "get_imbalance_labels",
            "get_missing_labels",
        ):
            getter = getattr(self, name, None)
            if callable(getter):
                return getter()
        raise RuntimeError(
            "this generator does not record deficit labels; "
            "call generate() first (families that record labels expose "
            "them here uniformly)"
        )
