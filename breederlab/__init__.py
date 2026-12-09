"""BreederLab statistical engine.

The engine is independent of any user interface. Every public analysis
function takes a pandas DataFrame plus a validated specification and
returns an immutable result object carrying estimates, degrees of freedom,
the statistical model, its assumptions and any warnings ("flags").
"""

__version__ = "0.2.1"
