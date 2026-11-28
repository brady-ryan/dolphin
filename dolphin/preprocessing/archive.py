"""This module queries public archives (MAST) for imaging of a strong lensing system,
downloads the science products, and converts them into the inputs expected by
:class:`~dolphin.preprocessing.image_cutout.ImageCutout` and
:class:`~dolphin.preprocessing.psf.PSF`."""

__author__ = "brady-ryan"

import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astroquery.mast import Observations

from dolphin.preprocessing.image_cutout import ImageCutout
from dolphin.preprocessing.psf import PSF
from dolphin.processor.files import FileSystem

# Science product types to download for each instrument, in order of preference.
# HST: CTE-corrected drizzled image (DRC) is preferred over the uncorrected one (DRZ).
# JWST: level 3 resampled mosaic (I2D).
_PRODUCT_TYPES = {
    "HST": ["DRC", "DRZ"],
    "JWST": ["I2D"],
}

# Header keywords describing the HDU structure, which must not be copied from an
# extension header into a primary header.
_STRUCTURAL_KEYWORDS = {
    "SIMPLE",
    "XTENSION",
    "BITPIX",
    "NAXIS",
    "NAXIS1",
    "NAXIS2",
    "EXTEND",
    "PCOUNT",
    "GCOUNT",
    "EXTNAME",
    "EXTVER",
    "INHERIT",
    "COMMENT",
    "HISTORY",
    "",
}


class ArchiveData:
    """This class finds and downloads imaging of a strong lensing system from the MAST
    archive, then prepares the files used by the `ImageCutout` and `PSF` classes."""

    def __init__(
        self,
        io_directory,
        lens_name,
        data_band,
        instrument,
        coordinates=None,
        target_name=None,
        search_radius=5.0,
    ):
        """Initiate the class from the following inputs:

        :param io_directory: path to the input/output directory. Should not end with slash.
        :type io_directory: `str`
        :param lens_name: name of the system, used for the `dolphin` file names
        :type lens_name: `str`
        :param data_band: filter to download, e.g., "F814W"
        :type data_band: `str`
        :param instrument: telescope which took the data, options are "HST" and "JWST"
        :type instrument: `str`
        :param coordinates: (optional) sky position of the lens. Either a `SkyCoord`,
          a tuple of (RA, Dec) in degrees, or a string parsable by `SkyCoord`, e.g.,
          "11h31m51.6s -12d31m57s". If `None`, `target_name` (or `lens_name`) is
          resolved with the CDS Sesame name resolver.
        :type coordinates: `SkyCoord`, `tuple` (`float`, `float`), or `str`
        :param target_name: (optional) name to resolve to coordinates if `coordinates`
          is not given. Defaults to `lens_name`.
        :type target_name: `str`
        :param search_radius: radius in arcseconds around the lens position within
          which an observation's footprint must fall
        :type search_radius: `float`
        """
        if instrument not in _PRODUCT_TYPES:
            raise ValueError(
                f"{instrument} is not supported! Options are: "
                f"{list(_PRODUCT_TYPES.keys())}"
            )

        self.io_directory = io_directory
        self.file_system = FileSystem(io_directory)
        self.lens_name = lens_name
        self.data_band = data_band
        self.instrument = instrument
        self.search_radius = search_radius
        self.coordinates = self.parse_coordinates(
            coordinates, target_name if target_name is not None else lens_name
        )

        self.observations = None
        self.full_image_file = None
        self.weight_image_file = None

    @staticmethod
    def parse_coordinates(coordinates, target_name=None):
        """Convert the user-supplied position into a `SkyCoord`.

        :param coordinates: `SkyCoord`, (RA, Dec) in degrees, string, or `None`
        :type coordinates: `SkyCoord`, `tuple` (`float`, `float`), `str`, or `None`
        :param target_name: name to resolve if `coordinates` is `None`
        :type target_name: `str`
        :return: position of the lens
        :rtype: `SkyCoord`
        """
        if isinstance(coordinates, SkyCoord):
            return coordinates
        if isinstance(coordinates, str):
            return SkyCoord(coordinates, unit=(u.hourangle, u.deg))
        if coordinates is not None:
            ra, dec = coordinates
            return SkyCoord(ra * u.deg, dec * u.deg)

        try:
            return SkyCoord.from_name(target_name)
        except Exception as error:
            raise ValueError(
                f"Could not resolve '{target_name}' to sky coordinates. Pass the "
                f"lens position explicitly with `coordinates`."
            ) from error

    def query_observations(self, instrument_name=None, include_exclusive=False):
        """Find calibrated imaging observations covering the lens in `data_band`.

        :param instrument_name: (optional) restrict to a specific camera, as named by
          MAST, e.g., "ACS/WFC", "WFC3/IR", or "NIRCAM/IMAGE"
        :type instrument_name: `str`
        :param include_exclusive: if `True`, keep observations still in their
          proprietary period (downloading them requires a MAST token)
        :type include_exclusive: `bool`
        :return: table of matching observations, sorted by exposure time
          (longest first)
        :rtype: `astropy.table.Table`
        """
        kwargs_query = {
            "coordinates": self.coordinates,
            "radius": self.search_radius * u.arcsec,
            "obs_collection": self.instrument,
            "dataproduct_type": "image",
            "calib_level": 3,
        }
        if instrument_name is not None:
            kwargs_query["instrument_name"] = instrument_name

        observations = Observations.query_criteria(**kwargs_query)

        band = self.data_band.upper()
        keep = np.array(
            [
                band in str(filters).upper().split(";")
                # HAP single-visit and skycell mosaics duplicate the standard
                # pipeline products, so only the standard products are kept
                and str(project).upper() != "HAP"
                for filters, project in zip(
                    observations["filters"], observations["project"]
                )
            ],
            dtype=bool,
        )
        if not include_exclusive:
            keep &= np.array(
                [str(r).upper() == "PUBLIC" for r in observations["dataRights"]],
                dtype=bool,
            )

        observations = observations[keep]
        observations.sort("t_exptime", reverse=True)
        self.observations = observations

        print(
            f"Found {len(observations)} {self.instrument} observation(s) of "
            f"{self.lens_name} in {self.data_band}."
        )
        return observations

    def select_observation(self, obs_id=None):
        """Pick one observation from the query results.

        :param obs_id: (optional) MAST `obs_id` of the observation to use. If `None`,
          the observation with the longest exposure time is used.
        :type obs_id: `str`
        :return: the selected observation
        :rtype: `astropy.table.Row`
        """
        if self.observations is None:
            self.query_observations()
        if len(self.observations) == 0:
            raise ValueError(
                f"No {self.instrument} observations of {self.lens_name} in "
                f"{self.data_band} were found."
            )

        if obs_id is None:
            return self.observations[0]

        matches = [
            row
            for row in self.observations
            if str(row["obs_id"]).lower() == obs_id.lower()
        ]
        if not matches:
            raise ValueError(
                f"{obs_id} is not among the queried observations: "
                f"{list(self.observations['obs_id'])}"
            )
        return matches[0]

    def get_science_product(self, observation):
        """Find the drizzled/resampled science image product of an observation.

        :param observation: observation as returned by
          :meth:`~dolphin.preprocessing.archive.ArchiveData.select_observation`
        :type observation: `astropy.table.Row`
        :return: the product to download
        :rtype: `astropy.table.Row`
        """
        products = Observations.get_product_list(observation)
        obs_id = str(observation["obs_id"]).lower()

        for product_type in _PRODUCT_TYPES[self.instrument]:
            # The product list also contains products of related (child or HAP)
            # observations, so only products of the observation itself are kept.
            for product in products:
                if (
                    str(product["obs_id"]).lower() == obs_id
                    and str(product["productSubGroupDescription"]).upper()
                    == product_type
                ):
                    return product

        raise ValueError(
            f"No {_PRODUCT_TYPES[self.instrument]} product found for "
            f"observation {observation['obs_id']}."
        )

    def download(self, obs_id=None, overwrite=False):
        """Download the science image of an observation and write the full science image
        (and, for HST, weight image) FITS files used by `ImageCutout` and `PSF`.

        :param obs_id: (optional) MAST `obs_id` to download. If `None`, the
          observation with the longest exposure time is used.
        :type obs_id: `str`
        :param overwrite: if `True`, download again even if the file already exists
        :type overwrite: `bool`
        :return: paths to the full science image and weight image (`None` for JWST)
        :rtype: `tuple` (`str`, `str` or `None`)
        """
        observation = self.select_observation(obs_id)
        product = self.get_science_product(observation)

        archive_dir = Path(
            self.file_system.get_archive_directory(self.lens_name, self.data_band)
        )
        archive_dir.mkdir(parents=True, exist_ok=True)
        raw_file = archive_dir / str(product["productFilename"])

        if overwrite or not raw_file.exists():
            print(f"Downloading {raw_file.name} from MAST...")
            status, message, _ = Observations.download_file(
                product["dataURI"], local_path=str(raw_file), cache=False
            )
            if status != "COMPLETE":
                raise RuntimeError(f"Download of {raw_file.name} failed: {message}")
        else:
            print(f"Using previously downloaded {raw_file.name}.")

        if self.instrument == "HST":
            full_image_file, weight_image_file = self.split_hst_drizzled_file(
                raw_file, archive_dir
            )
        else:
            # JWST i2d files already hold the SCI, ERR, and WHT extensions expected
            # by `ImageCutout` and `PSF`
            full_image_file, weight_image_file = raw_file, None

        self.full_image_file = str(full_image_file)
        self.weight_image_file = (
            None if weight_image_file is None else str(weight_image_file)
        )

        metadata = {
            "lens_name": self.lens_name,
            "data_band": self.data_band,
            "instrument": self.instrument,
            "camera": str(observation["instrument_name"]),
            "obs_id": str(observation["obs_id"]),
            "proposal_id": str(observation["proposal_id"]),
            "exposure_time": float(observation["t_exptime"]),
            "product_file": raw_file.name,
            "data_uri": str(product["dataURI"]),
            "ra": float(self.coordinates.icrs.ra.deg),
            "dec": float(self.coordinates.icrs.dec.deg),
            "full_image_file": self.full_image_file,
            "weight_image_file": self.weight_image_file,
        }
        with open(archive_dir / "archive_metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        return self.full_image_file, self.weight_image_file

    def split_hst_drizzled_file(self, raw_file, output_dir):
        """Split a multi-extension HST drizzled file (`_drc`/`_drz`) into single-HDU
        science and weight FITS files. The primary header is merged with each
        extension's header so that the target keywords (e.g., `RA_TARG`) and the WCS
        live in the same header, as `ImageCutout` and `PSF` expect.

        :param raw_file: path to the downloaded drizzled file
        :type raw_file: `str` or `Path`
        :param output_dir: directory to write the split files to
        :type output_dir: `str` or `Path`
        :return: paths to the science and weight files
        :rtype: `tuple` (`Path`, `Path`)
        """
        output_dir = Path(output_dir)
        full_image_file = (
            output_dir / f"full_image_{self.lens_name}_{self.data_band}.fits"
        )
        weight_image_file = (
            output_dir / f"weight_image_{self.lens_name}_{self.data_band}.fits"
        )

        with fits.open(raw_file) as hdul:
            primary_header = hdul[0].header
            for extension, out_file in [
                ("SCI", full_image_file),
                ("WHT", weight_image_file),
            ]:
                header = self.merge_headers(primary_header, hdul[extension].header)
                fits.PrimaryHDU(data=hdul[extension].data, header=header).writeto(
                    out_file, overwrite=True
                )

        return full_image_file, weight_image_file

    @staticmethod
    def merge_headers(primary_header, extension_header):
        """Combine a primary header with an extension header, with extension values
        taking priority. Structural keywords are dropped so that the result can be used
        as a primary header.

        :param primary_header: primary HDU header
        :type primary_header: `astropy.io.fits.Header`
        :param extension_header: extension HDU header
        :type extension_header: `astropy.io.fits.Header`
        :return: merged header
        :rtype: `astropy.io.fits.Header`
        """
        header = fits.Header()
        for source in (primary_header, extension_header):
            for card in source.cards:
                if card.keyword in _STRUCTURAL_KEYWORDS:
                    continue
                header[card.keyword] = (card.value, card.comment)
        return header

    def _check_downloaded(self):
        """Raise an error if no data has been downloaded yet."""
        if self.full_image_file is None:
            raise RuntimeError(
                "No data downloaded yet. Run "
                ":meth:`~dolphin.preprocessing.archive.ArchiveData.download` first."
            )

    def get_image_cutout(self):
        """Create an `ImageCutout` instance for the downloaded data, centered on the
        lens coordinates.

        :return: image cutout helper for the downloaded data
        :rtype: :class:`~dolphin.preprocessing.image_cutout.ImageCutout`
        """
        self._check_downloaded()
        return ImageCutout(
            self.io_directory,
            lens_name=self.lens_name,
            data_band=self.data_band,
            instrument=self.instrument,
            full_image_file=self.full_image_file,
            weight_image_file=self.weight_image_file,
            target_coordinates=self.coordinates,
        )

    def get_psf(self):
        """Create a `PSF` instance for the downloaded data.

        :return: PSF helper for the downloaded data
        :rtype: :class:`~dolphin.preprocessing.psf.PSF`
        """
        self._check_downloaded()
        return PSF(
            self.io_directory,
            lens_name=self.lens_name,
            data_band=self.data_band,
            instrument=self.instrument,
            full_image_file=self.full_image_file,
            weight_image_file=self.weight_image_file,
        )

    def prepare(self, obs_id=None, instrument_name=None, overwrite=False):
        """Query, download, and return the `ImageCutout` and `PSF` helpers in one step.
        The image cutout and PSF are then made with their usual methods, e.g.,
        :meth:`~dolphin.preprocessing.image_cutout.ImageCutout.make_image_cutout` and
        :meth:`~dolphin.preprocessing.psf.PSF.get_psf_candidates`.

        :param obs_id: (optional) MAST `obs_id` to download. If `None`, the
          observation with the longest exposure time is used.
        :type obs_id: `str`
        :param instrument_name: (optional) restrict to a specific camera, e.g.,
          "ACS/WFC" or "NIRCAM/IMAGE"
        :type instrument_name: `str`
        :param overwrite: if `True`, download again even if the file already exists
        :type overwrite: `bool`
        :return: image cutout and PSF helpers for the downloaded data
        :rtype: `tuple` (`ImageCutout`, `PSF`)
        """
        self.query_observations(instrument_name=instrument_name)
        self.download(obs_id=obs_id, overwrite=overwrite)
        return self.get_image_cutout(), self.get_psf()

    def clean_preprocessing_workspace(
        self, keep_archive_data=False, keep_metadata=True, dry_run=False
    ):
        """Remove the intermediate preprocessing products of this system and band,
        including the downloaded archival data, once the image cutout and PSF have been
        saved. See
        :meth:`~dolphin.processor.files.FileSystem.clean_preprocessing_workspace`.

        :param keep_archive_data: if `True`, keep the downloaded archival data
        :type keep_archive_data: `bool`
        :param keep_metadata: if `True`, keep `archive_metadata.json`
        :type keep_metadata: `bool`
        :param dry_run: if `True`, only report what would be removed
        :type dry_run: `bool`
        :return: paths of the files removed (or that would be removed)
        :rtype: `list` of `str`
        """
        removed_files = self.file_system.clean_preprocessing_workspace(
            lens_name=self.lens_name,
            data_band=self.data_band,
            keep_archive_data=keep_archive_data,
            keep_metadata=keep_metadata,
            dry_run=dry_run,
        )
        if not dry_run and not keep_archive_data:
            self.full_image_file = None
            self.weight_image_file = None
        return removed_files
