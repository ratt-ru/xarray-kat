import subprocess
import sys

# xarray imports every xarray.chunkmanagers entry point for any chunked
# operation, so importing the chunk manager must not import the backend
# (and with it katpoint), see https://github.com/ratt-ru/xarray-kat/issues/82
CHECK = """
import sys
import xarray_kat.meerkat_chunk_manager
heavy = {"xarray_kat.entrypoint", "xarray_kat.datatree_factory", "katpoint", "katdal"}
loaded = sorted(m for m in sys.modules if m.split(".")[0] in heavy or m in heavy)
assert not loaded, loaded
"""


def test_chunk_manager_does_not_import_the_backend():
  subprocess.run([sys.executable, "-c", CHECK], check=True, timeout=60)
