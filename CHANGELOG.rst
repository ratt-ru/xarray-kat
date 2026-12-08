Changelog
=========

X.Y.Z (DD-MM-YYYY)
------------------
* Add a contributor guide in ``AGENTS.md``, correct the documented DataTree node keys,
  and merge the ``test`` dependency group into ``dev`` (:pr:`88`)
* Support xarray 2026.12.0, which renamed ``_Chunks`` to ``Chunks``, and use ``DataTree.dataset``
  instead of the deprecated ``DataTree.ds`` (:pr:`87`)


0.0.9 (30-11-2026)
------------------
* Stop the chunk manager importing the backend, which broke chunked xarray operations
  in any process with xarray-kat and katpoint 1.0 installed (#82), and cap ``katpoint<1`` (:pr:`83`)
* Build with hatchling instead of uv_build (:pr:`85`)
* Require ``tensorstore>=0.1.87`` (:pr:`84`)
* Remove redundant copies from the read path: decode chunks in place, write chunks straight into
  ``compute``'s results, skip the final visibility store without calibration, and scale weights
  from the autocorrelations alone (:pr:`81`)

0.0.8 (30-10-2026)
------------------
* Keep as many reads in flight as TensorStore allows: size the read pipeline
  from ``TENSORSTORE_HTTP_REQUEST_CONCURRENCY``, add an ``open_datatree`` ``max_in_flight`` argument,
  complete reads as they finish, and require ``tensorstore>=0.1.86`` (:pr:`80`)

0.0.7 (30-10-2026)
------------------
* Await TensorStore reads in ``virtual_chunked`` read functions to fix a thread pool deadlock (:pr:`79`)
* Pin ``numpy<2.5`` to work around katpoint np.row_stack removal (:pr:`78`)
* Rename CORRPROD_REGEX to ANTENNA_RECEPTOR_REGEX (:pr:`74`)
* Depend on ``rarg-python-patterns`` (renamed ``rarg-multiton``) (:pr:`73`)
* Depend on ``rarg-multiton`` (:pr:`72`)
* Move testing dependencies into a dependency group (:pr:`71`)
* Fix lifecycle bugs in AsyncLoopSingleton (:pr:`70`)
* Removed ``interleaved_vfw_store`` (:pr:`69`)

0.0.6 (29-05-2026)
------------------
* Fix sign convention of UVW coordinates (:pr:`68`)
* Output active calibration corrections in katdal comparison script (:pr:`66`)
* Add a script for comparing MSv4 DataTree values against a katdal dataset (:pr:`65`)
* Add multiple scans to the katdal comparison test case (:pr:`64`)
* Improve warning message for ``chunked_array_type`` and ``chunks`` arguments (:pr:`63`)
* Revert: Allow unsupported arguments in entrypoint methods (:pr:`62`)

0.0.5 (20-05-2026)
------------------
* Allow unsupported arguments in entrypoint methods (:pr:`61`)
* Add a TTL to Multiton instances

0.0.4 (31-03-2026)
------------------
* Fix normalise_args incorrectly handling bound classmethods (:pr:`59`)

0.0.3 (18-03-2026)
------------------
* Update README.rst and document open_datatree (:pr:`58`)
* Test application of Van Vleck corrections (:pr:`57`)
* Add numba to optional testing dependencies (:pr:`56`)
* Correct application of calibration solutions (:pr:`55`)
* Add calibration solutions to SyntheticObservation. (:pr:`55`)

0.0.2 (05-03-2026)
------------------
* Re-enable Python 3.14 testing (:pr:`54`)
* Guard xradio and katdal imports with ``pytest.importorskip``.
  These packages or their dependencies do not yet have Python 3.14 releases. (:pr:`53`)
* Validate xarray-kat DataTree with xradio (:pr:`46`)
* Test against Python 3.13 in Pull Requests (:pr:`46`)

0.0.1 (17-02-2026)
-----------------
* Fix incorrect type hint export (:pr:`51`)
* Improve invalid ``van_vleck`` literal value exception (:pr:`50`)
* Support choosing the UVW sign convention (:pr:`49`)
* Add field and source dataset (:pr:`48`)
* Add pre-computed UVW coordinates (:pr:`47`)
* Test that xarray-kat and katdal produce the same data for the same data source (:pr:`45`)
* Support ``antenna_xds`` dataset (:pr:`44`)
* Test numerical correctness of transformation of archival data into MSv4 format (:pr:`43`)
* Pass batches through ``virtual_chunked`` stores to HTTP KVStores (:pr:`37`)
* Move generation of calibration solutions to top level tensorstores  (:pr:`37`)
* Setup github actions (:pr:`41`)
* Fix quantity typo (:pr:`40`)
* Update to tensorstore 0.1.81 to use Batches in ``virtual_chunked`` (:pr:`39`)
* Add a mock HTTP archive for testing (:pr:`38`)
* Fix handling of TensorStore in ReadWriteWorkItem (:pr:`36`)
* Only wrap TensorStores with LazilyIndexArrays in the unchunked case (:pr:`35`)
* Reset the origin of each TensorStore to zero for each partition/scan (:pr:`35`)
* Use ArchiveArrayMetadata dataclass in http store construction (:pr:`34`)
* Implement a Chunked Storage Manager (:pr:`33`)
* Support preferred chunking and ensure consistent chunking across visibilities, weights and flags  (:pr:`32`)
* Expand ``KatEntryPoint.open_dataset_parameters`` to include missing arguments (:pr:`31`)
* Apply calibration solutions (:pr:`30`)
* Encapsulate Telescope Data Products into a single class (:pr:`29`)
* Elide TelstateDatasource argument to scaled weight store (:pr:`28`)
* Rename GroupFactory to DataTreeFactory (:pr:`27`)
* Apply Weight Scaling (:pr:`26`)
* Apply Van Vleck Corrections (:pr:`25`)
* Add numba as an optional dependency (:pr:`25`)
* Add ``KatEntryPoint.url`` class variable (:pr:`24`)
* Support selection on scan states (:pr:`23`)
* Engage Multiton instance if it has already been created (:pr:`20`)
* Vendor van Fleck transformation code from katdal (:pr:`19`, :pr:`22`)
* Pass ``capture_block_id`` and ``stream_name`` to ``TelstateDataSource.from_url`` (:pr:`18`, :pr:`21`)
* Add missing SensorGetter import (:pr:`17`)
* Correct typo in README (:pr:`14`)
* Add missing katpoint dependency (:pr:`13`)
* Split MeerKAT observations by scan (:pr:`11`)
* Convert slices into an immutable key value (:pr:`10`)
* Vendor katdal telstate and SensorCache code (:pr:`9`)
* Change Multiton instance lock to be re-entrant (:pr:`8`)
* Zero missing correlator data (visibility) data (:pr:`7`)
* Refactor code base to use multitons for tensorstore http stores (:pr:`6`)
* Move reshape and transpose functionality out of ``tensorstore.virtual_chunked`` into ``xarray.BackedArray.__getitem__`` (:pr:`1`).
* Delegate creation of unpickleable ``tensorstore.virtual_chunked`` stores into a pickleable ``MeerkatStoreProvider`` (:pr:`1`)
