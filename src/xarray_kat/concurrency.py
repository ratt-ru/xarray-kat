"""Read concurrency defaults.

:mod:`xarray_kat.meerkat_chunk_manager` imports this module, and xarray
imports that in any process where xarray-kat is installed, through the
``xarray.chunkmanagers`` entry point. Keep it free of backend imports.
"""

import functools
import os

#: Overrides tensorstore's default HTTP request concurrency
HTTP_REQUEST_CONCURRENCY_ENV = "TENSORSTORE_HTTP_REQUEST_CONCURRENCY"
#: tensorstore's documented default HTTP request concurrency
DEFAULT_HTTP_REQUEST_CONCURRENCY = 32
#: Chunk reads in flight per HTTP request in flight. Each chunk is read as
#: three work items (visibilities, weights and flags) that all need its
#: visibility chunk, while its flag and weight chunks usually span several
#: visibility chunks (MeerKAT stores them in larger chunks), so three work
#: items need about one request
READS_PER_REQUEST = 3


@functools.cache
def default_max_in_flight() -> int:
  """Enough chunk reads in flight to keep tensorstore's HTTP request
  concurrency busy. Cached: tensorstore also reads the environment
  variable only once."""
  try:
    concurrency = int(
      os.environ.get(HTTP_REQUEST_CONCURRENCY_ENV, DEFAULT_HTTP_REQUEST_CONCURRENCY)
    )
  except ValueError:
    concurrency = DEFAULT_HTTP_REQUEST_CONCURRENCY
  return READS_PER_REQUEST * max(concurrency, 1)
