"""Tests for the archive module."""

import json
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import numpy as np
import numpy.testing as npt
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from dolphin.preprocessing.archive import ArchiveData
from dolphin.preprocessing.image_cutout import ImageCutout
from dolphin.preprocessing.psf import PSF

_MAST = "dolphin.preprocessing.archive.Observations"


def make_observations():
    """Mock MAST observation table."""
    return Table(
        {
            "obs_id": ["obs_short", "obs_long", "obs_hap", "obs_other", "obs_private"],
            "filters": ["F814W", "F814W", "F814W", "F555W", "F814W"],
            "project": ["HST", "HST", "HAP", "HST", "HST"],
            "dataRights": ["PUBLIC", "PUBLIC", "PUBLIC", "PUBLIC", "EXCLUSIVE_ACCESS"],
            "t_exptime": [100.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "instrument_name": ["ACS/WFC"] * 5,
            "proposal_id": ["1234"] * 5,
        }
    )


def make_products(obs_id, product_types, filename_suffix="drc"):
    """Mock MAST product table, including products of a related HAP observation."""
    rows = [
        {
            "obs_id": f"hst_1234_01_acs_wfc_f814w_{obs_id}",
            "productSubGroupDescription": product_types[0],
            "productFilename": f"hst_{obs_id}_{filename_suffix}.fits",
            "dataURI": f"mast:HST/product/hst_{obs_id}_{filename_suffix}.fits",
        }
    ]
    for product_type in product_types:
        rows.append(
            {
                "obs_id": obs_id,
                "productSubGroupDescription": product_type,
                "productFilename": f"{obs_id}_{product_type.lower()}.fits",
                "dataURI": f"mast:HST/product/{obs_id}_{product_type.lower()}.fits",
            }
        )
    return Table(rows=rows)


def write_drizzled_file(path):
    """Write a small multi-extension file shaped like an HST drizzled product."""
    primary = fits.PrimaryHDU()
    primary.header["RA_TARG"] = 172.96
    primary.header["DEC_TARG"] = -12.53
    primary.header["TELESCOP"] = "HST"

    sci = fits.ImageHDU(data=np.full((6, 5), 2.0, dtype=np.float32), name="SCI")
    sci.header["CTYPE1"] = "RA---TAN"
    sci.header["CD1_1"] = -1.4e-5
    sci.header["BUNIT"] = "ELECTRONS/S"
    wht = fits.ImageHDU(data=np.full((6, 5), 500.0, dtype=np.float32), name="WHT")
    wht.header["CTYPE1"] = "RA---TAN"
    ctx = fits.ImageHDU(data=np.ones((6, 5), dtype=np.int32), name="CTX")

    fits.HDUList([primary, sci, wht, ctx]).writeto(path, overwrite=True)


def fake_download(uri, local_path, cache):
    """Mock of `Observations.download_file` that writes a drizzled file."""
    write_drizzled_file(local_path)
    return "COMPLETE", None, None


class TestArchiveData:
    def setup_method(self):
        self.coordinates = SkyCoord(172.96443 * u.deg, -12.53292 * u.deg)

    def make_archive(self, tmp_path, instrument="HST"):
        return ArchiveData(
            str(tmp_path),
            lens_name="RXJ1131",
            data_band="F814W",
            instrument=instrument,
            coordinates=self.coordinates,
        )

    def test_invalid_instrument(self, tmp_path):
        with pytest.raises(ValueError):
            ArchiveData(
                str(tmp_path),
                lens_name="RXJ1131",
                data_band="F814W",
                instrument="INVALID",
                coordinates=(1.0, 2.0),
            )

    def test_parse_coordinates(self):
        coord = ArchiveData.parse_coordinates(self.coordinates)
        assert coord is self.coordinates

        coord = ArchiveData.parse_coordinates((172.96443, -12.53292))
        npt.assert_almost_equal(coord.ra.deg, 172.96443)
        npt.assert_almost_equal(coord.dec.deg, -12.53292)

        coord = ArchiveData.parse_coordinates("11h31m51.4s -12d31m58.5s")
        npt.assert_almost_equal(coord.ra.deg, 172.96417, decimal=4)
        npt.assert_almost_equal(coord.dec.deg, -12.53292, decimal=4)

    @patch("dolphin.preprocessing.archive.SkyCoord.from_name")
    def test_parse_coordinates_from_name(self, mock_from_name):
        mock_from_name.return_value = self.coordinates
        coord = ArchiveData.parse_coordinates(None, "RX J1131-1231")
        mock_from_name.assert_called_once_with("RX J1131-1231")
        assert coord is self.coordinates

        mock_from_name.side_effect = Exception("not found")
        with pytest.raises(ValueError, match="coordinates"):
            ArchiveData.parse_coordinates(None, "unknown lens")

    @patch(f"{_MAST}.query_criteria")
    def test_query_observations(self, mock_query, tmp_path):
        mock_query.return_value = make_observations()
        archive = self.make_archive(tmp_path)

        observations = archive.query_observations(instrument_name="ACS/WFC")

        kwargs = mock_query.call_args.kwargs
        assert kwargs["obs_collection"] == "HST"
        assert kwargs["instrument_name"] == "ACS/WFC"
        assert kwargs["calib_level"] == 3
        assert kwargs["coordinates"] is self.coordinates
        # wrong band, HAP, and proprietary data are removed; sorted by exposure time
        assert list(observations["obs_id"]) == ["obs_long", "obs_short"]

        observations = archive.query_observations(include_exclusive=True)
        assert list(observations["obs_id"]) == [
            "obs_private",
            "obs_long",
            "obs_short",
        ]
        assert "instrument_name" not in mock_query.call_args.kwargs

    @patch(f"{_MAST}.query_criteria")
    def test_query_observations_jwst_filters(self, mock_query, tmp_path):
        observations = make_observations()
        observations["filters"] = ["CLEAR;F814W", "F814W2", "F814W", "F555W", "F814W"]
        mock_query.return_value = observations
        archive = self.make_archive(tmp_path, instrument="JWST")

        result = archive.query_observations()
        assert list(result["obs_id"]) == ["obs_short"]

    @patch(f"{_MAST}.query_criteria")
    def test_select_observation(self, mock_query, tmp_path):
        mock_query.return_value = make_observations()
        archive = self.make_archive(tmp_path)

        assert archive.select_observation()["obs_id"] == "obs_long"
        assert archive.select_observation("OBS_SHORT")["obs_id"] == "obs_short"
        with pytest.raises(ValueError, match="not among"):
            archive.select_observation("missing")

        mock_query.return_value = make_observations()[:0]
        archive.observations = None
        with pytest.raises(ValueError, match="No HST observations"):
            archive.select_observation()

    @patch(f"{_MAST}.get_product_list")
    def test_get_science_product(self, mock_products, tmp_path):
        archive = self.make_archive(tmp_path)
        observation = make_observations()[1]

        # DRC is preferred over DRZ, and products of related observations ignored
        mock_products.return_value = make_products("obs_long", ["DRZ", "DRC"])
        product = archive.get_science_product(observation)
        assert product["productFilename"] == "obs_long_drc.fits"

        mock_products.return_value = make_products("obs_long", ["DRZ"])
        product = archive.get_science_product(observation)
        assert product["productFilename"] == "obs_long_drz.fits"

        mock_products.return_value = make_products("obs_long", ["FLT"])
        with pytest.raises(ValueError, match="No"):
            archive.get_science_product(observation)

    def test_merge_headers(self):
        primary = fits.Header({"SIMPLE": True, "RA_TARG": 1.0, "BUNIT": "OLD"})
        extension = fits.Header(
            {"XTENSION": "IMAGE", "EXTNAME": "SCI", "BUNIT": "NEW", "CD1_1": 2.0}
        )
        header = ArchiveData.merge_headers(primary, extension)
        assert header["RA_TARG"] == 1.0
        assert header["BUNIT"] == "NEW"
        assert header["CD1_1"] == 2.0
        for keyword in ["SIMPLE", "XTENSION", "EXTNAME"]:
            assert keyword not in header

    def test_split_hst_drizzled_file(self, tmp_path):
        archive = self.make_archive(tmp_path)
        raw_file = tmp_path / "test_drc.fits"
        write_drizzled_file(raw_file)

        full_file, weight_file = archive.split_hst_drizzled_file(raw_file, tmp_path)

        assert full_file.name == "full_image_RXJ1131_F814W.fits"
        assert weight_file.name == "weight_image_RXJ1131_F814W.fits"
        with fits.open(full_file) as hdul:
            assert len(hdul) == 1
            npt.assert_array_equal(hdul[0].data, 2.0)
            assert hdul[0].header["RA_TARG"] == 172.96
            assert hdul[0].header["CTYPE1"] == "RA---TAN"
            assert hdul[0].header["BUNIT"] == "ELECTRONS/S"
        with fits.open(weight_file) as hdul:
            npt.assert_array_equal(hdul[0].data, 500.0)
            assert hdul[0].header["RA_TARG"] == 172.96

    @patch(f"{_MAST}.download_file", side_effect=fake_download)
    @patch(f"{_MAST}.get_product_list")
    @patch(f"{_MAST}.query_criteria")
    def test_download_hst(self, mock_query, mock_products, mock_download, tmp_path):
        mock_query.return_value = make_observations()
        mock_products.return_value = make_products("obs_long", ["DRC"])
        archive = self.make_archive(tmp_path)

        full_file, weight_file = archive.download()

        archive_dir = Path(
            archive.file_system.get_archive_directory("RXJ1131", "F814W")
        )
        assert (archive_dir / "obs_long_drc.fits").exists()
        assert full_file == str(archive_dir / "full_image_RXJ1131_F814W.fits")
        assert weight_file == str(archive_dir / "weight_image_RXJ1131_F814W.fits")
        assert Path(full_file).exists() and Path(weight_file).exists()
        mock_download.assert_called_once()

        with open(archive_dir / "archive_metadata.json") as f:
            metadata = json.load(f)
        assert metadata["obs_id"] == "obs_long"
        assert metadata["product_file"] == "obs_long_drc.fits"
        npt.assert_almost_equal(metadata["ra"], 172.96443)

        # an existing download is reused unless `overwrite=True`
        archive.download()
        assert mock_download.call_count == 1
        archive.download(overwrite=True)
        assert mock_download.call_count == 2

    @patch(f"{_MAST}.download_file")
    @patch(f"{_MAST}.get_product_list")
    @patch(f"{_MAST}.query_criteria")
    def test_download_jwst(self, mock_query, mock_products, mock_download, tmp_path):
        mock_query.return_value = make_observations()
        mock_products.return_value = make_products("obs_long", ["I2D"])
        mock_download.return_value = ("COMPLETE", None, None)
        archive = self.make_archive(tmp_path, instrument="JWST")

        full_file, weight_file = archive.download()

        assert full_file.endswith("obs_long_i2d.fits")
        assert weight_file is None

    @patch(f"{_MAST}.download_file")
    @patch(f"{_MAST}.get_product_list")
    @patch(f"{_MAST}.query_criteria")
    def test_download_failure(self, mock_query, mock_products, mock_download, tmp_path):
        mock_query.return_value = make_observations()
        mock_products.return_value = make_products("obs_long", ["DRC"])
        mock_download.return_value = ("ERROR", "HTTP 500", None)
        archive = self.make_archive(tmp_path)

        with pytest.raises(RuntimeError, match="HTTP 500"):
            archive.download()

    def test_helpers_require_download(self, tmp_path):
        archive = self.make_archive(tmp_path)
        with pytest.raises(RuntimeError):
            archive.get_image_cutout()
        with pytest.raises(RuntimeError):
            archive.get_psf()

    @patch(f"{_MAST}.download_file", side_effect=fake_download)
    @patch(f"{_MAST}.get_product_list")
    @patch(f"{_MAST}.query_criteria")
    def test_prepare(self, mock_query, mock_products, mock_download, tmp_path):
        mock_query.return_value = make_observations()
        mock_products.return_value = make_products("obs_short", ["DRC"])
        archive = self.make_archive(tmp_path)

        cutout, psf = archive.prepare(obs_id="obs_short", instrument_name="ACS/WFC")

        assert mock_query.call_args.kwargs["instrument_name"] == "ACS/WFC"
        assert isinstance(cutout, ImageCutout)
        assert isinstance(psf, PSF)
        for helper in (cutout, psf):
            assert helper.lens_name == "RXJ1131"
            assert helper.data_band == "F814W"
            assert helper.instrument == "HST"
            assert helper.full_image_file == archive.full_image_file
            assert helper.weight_image_file == archive.weight_image_file
        assert cutout.target_coordinates is self.coordinates

    @patch(f"{_MAST}.download_file", side_effect=fake_download)
    @patch(f"{_MAST}.get_product_list")
    @patch(f"{_MAST}.query_criteria")
    def test_clean_preprocessing_workspace(
        self, mock_query, mock_products, mock_download, tmp_path
    ):
        mock_query.return_value = make_observations()
        mock_products.return_value = make_products("obs_long", ["DRC"])
        archive = self.make_archive(tmp_path)
        full_file, _ = archive.download()

        removed = archive.clean_preprocessing_workspace(dry_run=True)
        assert len(removed) == 3
        assert archive.full_image_file == full_file

        removed = archive.clean_preprocessing_workspace()
        assert len(removed) == 3
        assert not Path(full_file).exists()
        archive_dir = Path(
            archive.file_system.get_archive_directory("RXJ1131", "F814W")
        )
        assert (archive_dir / "archive_metadata.json").exists()
        with pytest.raises(RuntimeError):
            archive.get_image_cutout()
