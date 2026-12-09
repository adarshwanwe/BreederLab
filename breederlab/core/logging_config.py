"""Developer logging. The engine logs to the 'breederlab' logger only;
applications decide where the records go."""

import logging

logger = logging.getLogger("breederlab")
logger.addHandler(logging.NullHandler())
