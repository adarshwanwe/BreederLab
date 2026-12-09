"""Domain exceptions.

Exceptions are raised only for conditions under which *no* valid result can
be produced (e.g. a column that does not exist, zero error degrees of
freedom). Conditions that still allow a result but limit its interpretation
are reported as :class:`breederlab.core.flags.Flag` objects instead.
"""


class BreederLabError(Exception):
    """Base class for all BreederLab errors."""


class SpecificationError(BreederLabError):
    """The analysis specification does not match the data (bad column names etc.)."""


class DesignError(BreederLabError):
    """The data do not form a valid instance of the requested experimental design."""


class EstimationError(BreederLabError):
    """A quantity is not estimable from the data (e.g. zero error df)."""
