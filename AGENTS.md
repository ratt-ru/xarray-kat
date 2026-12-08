# xarray-kat: xarray MSv4 view over the MeerKAT archive

[ratt-ru/xarray-kat](https://github.com/ratt-ru/xarray-kat) reads radio
astronomy observations from the MeerKAT archive over http(s) or S3 and
presents them as an xarray DataTree following the
[Measurement Set v4](https://xradio.readthedocs.io/en/stable/measurement_set/schema.html)
schema defined by xradio. Correctness of the MSv4 mapping and faithful
representation of archive data come first.

```python
import xarray
dt = xarray.open_datatree(
  url, engine="xarray-kat", chunked_array_type="xarray-kat", chunks={}
)
```

The user-facing behaviour and every `open_datatree` argument are documented
in [README.rst](README.rst). Keep the code and the README in agreement.

## Where things live

All paths are under [`src/xarray_kat/`](src/xarray_kat).

- `entrypoint.py`: the xarray backend entrypoint and the `open_datatree`
  arguments.
- `datatree_factory.py`: builds one DataTree node per scan, with its
  correlated dataset, `antenna_xds` and `field_and_source_base_xds`.
- `array.py`: backend arrays presenting archive data as
  `(time, baseline_id, frequency, polarization)`.
- `meerkat_chunk_manager.py`: the `xarray-kat` chunked array type, which
  exists to speed up `.load()`. It is not a general chunked array.
- `stores/`: TensorStores reading archive chunks and deriving the final
  visibilities, weights and flags.
- `concurrency.py`: read concurrency defaults.
- `async_loop.py`: the event loop that TensorStore read functions run on.
- `third_party/vendored/katdal/`: code vendored from katdal. Avoid changing
  it if at all possible, and it is excluded from ruff.
- `cli.py`: the `xarray-kat` command line tool. Its `cmp-vs-katdal`
  sub-command, implemented in `scripts/katdal_compare.py`, compares the
  DataTree's values against katdal for an archive observation.

## Rules

- **Imports.** Use absolute imports (`from xarray_kat.utils import ...`),
  not relative ones.
- **Read functions await.** A TensorStore `virtual_chunked` read function
  must `await` reads of other stores, never block on `.result()`, which can
  deadlock TensorStore's thread pool. Push CPU work off the event loop with
  `asyncio.to_thread`.
- **The chunk manager stays light.** xarray imports
  `meerkat_chunk_manager.py` in every process where xarray-kat is installed.
  Neither it nor `concurrency.py` may import the backend (katpoint, the
  vendored katdal, `entrypoint.py`).

## Tooling

This package is managed by `uv`.

- Install: `uv sync`. The `dev` dependency group, which uv installs by
  default, holds the test and development tools. The `numba` extra adds
  numba for users; the `dev` group already includes it.
- Test: `uv run py.test tests`. Tests in
  [test_basic.py](tests/test_basic.py) run against the real archive and are
  skipped unless a JWT token is filled in.
- Pre-commit hooks (ruff, ruff-format, mypy and file hygiene) gate commits;
  run them before proposing a change as done:
  `uv run pre-commit run -a`
- Style: ruff with **2-space indent** and line length 88. Python 3.11 and up.
- Versioning: tbump (`uv run tbump <new-version>`); never
  hand-edit version strings.
- [Changelog](CHANGELOG.rst): add an entry under the unreleased section
  with each PR.

## Test data

Tests don't need the real archive. [conftest.py](tests/conftest.py) builds
synthetic observations and serves them from a mock HTTP archive:

- `SyntheticObservation` generates telstate metadata (an RDB file), chunked
  visibility, flag and weight arrays, and activity and target sensor data for
  a list of scans (`add_scan`).
- `add_sensor_data`, `telstate_to_rdb` and `dict_to_rdb` write telstate.
- `setup_mock_archive_server`, `create_mock_jwt` and `configure_mock_archive`
  serve the RDB and `.npy` chunks through pytest-httpserver.
- Fixtures: `simple_mock_server` (a default observation),
  `mock_archive_server` (a factory taking `ntime`, `nfreq`, `nants` and
  `scan_configs`), `synthetic_observation` (a factory), `mock_observation`
  and `mock_archive` (saved to disk).

```python
def test_my_feature(simple_mock_server):
  url, cbid, token = simple_mock_server
  rdb_url = f"{url}{cbid}/{cbid}_sdp_l0.full.rdb?token={token}"
  dt = xarray.open_datatree(rdb_url, engine="xarray-kat")
```

Sensors must be added as mutable time series
(`telstate.add(key, value, ts=..., immutable=False)`), or no scans are
found.

**Scan boundaries after `slew` or `stop`.** To start a scan at dump `n`
after a `slew` or `stop` scan, give the earlier scan `range(0, n - 1)` and
the later one `range(n - 1, ...)`. Check the resulting scan lengths in
your test.

[test_katdal.py](tests/test_katdal.py) checks values against katdal on the
same mock archive, and [test_xradio.py](tests/test_xradio.py) checks the
tree against xradio's MSv4 schema.
