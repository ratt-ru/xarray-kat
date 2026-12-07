import numpy as np
import pytest
import xarray
from pytest_httpserver import HTTPServer

from tests.conftest import (
  SyntheticObservation,
  setup_mock_archive_server,
)

katdal = pytest.importorskip("katdal")


class TestKatdal:
  @pytest.mark.parametrize("uvw_sign_convention", ["fourier", "casa"])
  @pytest.mark.parametrize("applycal", ["", "all"])
  @pytest.mark.parametrize("van_vleck", ["off", "autocorr"])
  def test_katdal_mock_server_basic(
    self, httpserver: HTTPServer, applycal, uvw_sign_convention, van_vleck, tmp_path
  ):
    """Tests that xarray-kat and katdal return the same data from the same datasource"""
    obs = SyntheticObservation("1234567890", ntime=25, nfreq=16, nants=4)
    obs.add_scan(range(0, 8), "track", "PKS1934")
    obs.add_scan(range(8, 20), "scan", "3C286")
    obs.add_scan(range(20, 25), "track", "PKS1934")
    if applycal:
      obs.add_calibration_solutions()
    obs.save_to_directory(tmp_path)

    _ = setup_mock_archive_server(
      httpserver, tmp_path, "1234567890", require_auth=False
    )

    base_url = httpserver.url_for("/")
    rdb_url = f"{base_url}1234567890/1234567890_sdp_l0.full.rdb"

    ds = katdal.open(rdb_url, applycal=applycal, van_vleck=van_vleck)
    dt = xarray.open_datatree(
      rdb_url,
      engine="xarray-kat",
      uvw_sign_convention=uvw_sign_convention,
      applycal=applycal,
      van_vleck=van_vleck,
    )

    def reorder_katdal_data(data, ntime):
      return (
        data[..., obs.corrprod_argsort]
        .reshape(ntime, obs.nfreq, obs.nbl, obs.npol)
        .transpose(0, 2, 1, 3)
      )

    for key, node in dt.children.items():
      scans = list(set(map(int, node.dataset.scan_name.values)))
      ds.select(scans=scans)
      ntime = node.sizes["time"]

      xarray_kat_vis = node.VISIBILITY.data
      katdal_vis = reorder_katdal_data(ds.vis[:], ntime)
      np.testing.assert_allclose(xarray_kat_vis, katdal_vis)

      xarray_kat_weight = node.WEIGHT.data
      katdal_weights = reorder_katdal_data(ds.weights[:], ntime)
      np.testing.assert_allclose(xarray_kat_weight, katdal_weights)

      xarray_kat_flags = node.FLAG.data
      katdal_flags = reorder_katdal_data(ds.flags[:], ntime)
      np.testing.assert_array_equal(xarray_kat_flags != 0, katdal_flags)

      xarray_kat_uvw = node.UVW.data
      katdal_uvw = np.stack([ds.u, ds.v, ds.w], axis=2)[:, obs.corrprod_argsort]
      if uvw_sign_convention == "fourier":
        katdal_uvw = -katdal_uvw
      np.testing.assert_allclose(xarray_kat_uvw, katdal_uvw[:, :: obs.npol])
