from pathlib import Path

import numpy as np
import astropy.io.fits as fits
from astropy.time import Time, TimeDelta
import astropy.units as u
import matplotlib.pyplot as plt
from sunpy.net import Fido, attrs as a
from sunpy import map as map
import dkist
import os
from scipy import interpolate as interp
from scipy import fft, ndimage
import scipy.optimize as opt
import bisect
from collections import OrderedDict
from itertools import chain
import dask.array as da

class Config:
    """
    Specifies all settings, paths, and other metaparameters used in the alignment
    """

    def __init__(
        self,
        path_to_dkist_data: str,
        path_to_sunpy: str,
        # wavelength_index = None,
        raster_repeats = None,
        verbose = False,
        grid_search = False,
    ):
        """
        Initializes the configuration settings for the alignment pipeline.

        Parameters:
        -----------
        path_to_dkist_data (str): The folder path where the DKIST .fits and .asdf files are stored.
        path_to_sunpy (str): The local directory path used by SunPy to download HMI data. 
        raster_repeats (int or list, optional): The raster repeat index or list of indices to process. Default is None.
        verbose (bool, optional): If True, prints detailed status logs during execution. Default is False.
        grid_search (bool, optional): If True, performs a grid search for initial alignment. Default is False.
        """
        self.path_to_dkist_data = path_to_dkist_data
        self.path_to_sunpy = path_to_sunpy
        # self.wavelength_index = wavelength_index
        self.raster_repeats = raster_repeats
        self.verbose = verbose
        self.grid_search = grid_search

    def log(self, *args, **kwargs):
        """
        Prints log messages to standard output if verbose is true.

        Parameters:
        -----------
        *args: Variable length argument list to pass to the print function.
        **kwargs: Arbitrary keyword arguments to pass to the print function.
        """
        if self.verbose:
            print(*args, **kwargs)
        



# TODO: I think it would be good to add a class for holding data to clean up the code. But we can defer this for now and focus on getting the alignment working first.

class DataLoader:
    """
    Loads the DKIST and HMI data, extracts neccessary info from headers or shapes, saves it to be used later
    """

    def __init__(self, cfg: Config):
        """
        Initializes the data loader, automatically triggering header loading, intensity mapping, and HMI fetching.

        Parameters:
        -----------
        cfg (Config): An instance of the Config class containing file paths and settings.
        """
        self.cfg = cfg

        # DKIST header / raster-repeat bookkeeping. get_dkist_headers() also sets
        # self.slits_per_repeat, self.repeat_count, self.selected_raster_repeats,
        # and self.repeat_ranges as a side effect.
        self.cfg.log("Loading DKIST headers")
        self.fixed_keywords, self.changing_keywords, self.fits_files = self.get_dkist_headers()

        # DKIST time span
        self.start_time, self.end_time = self.get_time(self.changing_keywords)
        self.cfg.log(f"DKIST time span: {self.start_time} to {self.end_time}")

        # DKIST intensity map
        self.cfg.log("Building DKIST intensity map")
        self.intensities = self.get_dkist_wavelengths()

        if self.intensities.shape[0] != len(self.changing_keywords["DATE-AVG"]):
            raise ValueError(
                "DKIST intensity rows do not match the selected raster repeat headers: "
                f"intensities={self.intensities.shape[0]}, headers={len(self.changing_keywords['DATE-AVG'])}"
            )

        # HMI reference data
        self.cfg.log("Loading HMI reference data")
        self.middle_hmix, self.middle_hmiy, self.middle_hmi_data, self.hmi_files = self.load_hmi(
            Time(self.start_time), Time(self.end_time)
        )
        self.cfg.log("Data loading complete")

        # HMI timestamps
        self.get_all_hmi_times(self.hmi_files)

    def get_time(self, changing_keywords):
        """
        Gets the start and end times of the DKIST data in the folder

        Parameters:
        -----------
        changing_keywords (dict): A dictionary of lists containing changing header values, including the key 'DATE-AVG'.

        Returns:
        ---------
        tuple: A tuple containing the (start time, end time) of the DKIST data in the folder
        """
        return (changing_keywords["DATE-AVG"][0], changing_keywords["DATE-AVG"][-1])

    def _normalize_raster_repeat_selection(self, repeat_count):
        """
        Validates and normalizes the user-selected raster repeats against the total available repeats in the dataset.

        Parameters:
        -----------
        repeat_count (int): The total number of complete raster repeats found in the files.

        Returns:
        --------
        list: A validated list of integer indices representing the selected raster repeats.
        """
        selection = self.cfg.raster_repeats

        if selection is None:
            return list(range(repeat_count))

        if isinstance(selection, (int, np.integer)):
            requested = [int(selection)]
        else:
            requested = [int(value) for value in selection]

        if not requested:
            raise ValueError("raster_repeats must select at least one repeat")

        if any(value < 0 for value in requested):
            raise ValueError("raster_repeats cannot contain negative repeat indices")

        if 0 in requested:
            selected = requested
        elif max(requested) <= repeat_count:
            selected = [value - 1 for value in requested]
        else:
            selected = requested

        if any(value >= repeat_count for value in selected):
            raise ValueError(
                f"Requested raster repeat(s) {requested} exceed available repeats {repeat_count}"
            )

        return selected

    def normalize(self, arr):
        """
        Normalizes a data array using robust percentile clipping (1st to 99th percentile) to handle bad pixels.

        Parameters:
        -----------
        arr (numpy.ndarray): The raw input array to be normalized.

        Returns:
        --------
        numpy.ndarray: The normalized array scaled between roughly -0.5 and 0.5 with zero median.
        """
        arr = np.asarray(arr, dtype=float)

        # Use robust percentile limits so isolated bad pixels do not dominate scaling.
        finite_mask = np.isfinite(arr)
        if not np.any(finite_mask):
            return np.full_like(arr, np.nan, dtype=float)

        p_low, p_high = np.nanpercentile(arr[finite_mask], [1.0, 99.0])
        clipped = np.clip(arr, p_low, p_high)

        center = np.nanmedian(clipped)
        scale = p_high - p_low

        # Avoid divide-by-zero for near-constant arrays.
        if not np.isfinite(scale) or scale <= 0:
            return clipped - center

        normalized = (clipped - center) / scale
        return normalized

    def load_hmi(self, start_time: Time, end_time: Time):
        """
        Downloads all HMI data within one minute of the passed time interval

        Parameters:
        -----------
        start_time (Time): The start time of the interval
        end_time (Time): The end time of the interval

        Returns:
        --------
        tuple: A tuple containing (middle_hmix, middle_hmiy, middle_hmi_data, hmi_files).
        """
        self.cfg.log(f"Searching HMI data from {start_time.isot} to {end_time.isot}")

        search_results = Fido.search(
            a.Instrument.hmi,
            a.Physobs("intensity"),
            a.Time(start_time - 1 * u.minute, end_time + 1 * u.minute),
        )

        hmi_files = Fido.fetch(
            search_results, path=self.cfg.path_to_sunpy, progress=self.cfg.verbose, site="NSO"
        )
        self.cfg.log(f"Fetched {len(hmi_files)} HMI files")

        hmi = map.Map(hmi_files[len(hmi_files)//2])

        coordinates = map.all_coordinates_from_map(hmi)

        middle_hmix = coordinates.Tx
        middle_hmiy = coordinates.Ty
        
        middle_hmi_data = hmi.data

        middle_hmi_data = self.normalize(middle_hmi_data)

        return middle_hmix, middle_hmiy, middle_hmi_data, hmi_files
    
    def get_all_hmi_times(self, hmi_files):
        """
        Extracts and stores the timestamps for every downloaded HMI FITS file.

        Parameters:
        -----------
        hmi_files (list): A list of file paths pointing to the downloaded HMI FITS files.
        """
        hmi_times = []

        # Only the timestamp is needed, so skip decompressing the 4k x 4k images.
        placeholder = np.zeros((1, 1))
        for file in hmi_files:
            with fits.open(file) as hdus:
                # Repair malformed cards (present in some HMI headers), as map.Map does
                hdus.verify("silentfix")
                header = next(hdu.header for hdu in hdus if hdu.header.get("NAXIS") == 2)
                hmi = map.Map(placeholder, header)

            image_time = Time(hmi.date)

            hmi_times.append(image_time)

        self.hmi_times = hmi_times
        self.cfg.log(f"Loaded timestamps for {len(hmi_times)} HMI files")

    def get_dkist_wavelengths(self):
        """
        Returns a 2D spatial intensity map where each pixel contains the average
        intensity of the brightest/most intense wavelength samples (above 95th percentile) from the DKIST dataset.
        Returns:
        ----------
        mean_data(numpy.ndarray): A 2D array of the mean intensity values across the wavelength samples above the threshold of 95th percentile
        """
        first_file_path = next(Path(self.cfg.path_to_dkist_data).glob("*.fits"))
        with fits.open(first_file_path, mmep = True) as header_data_unit: #opens fits file wiith memory mapping
            slit_1_data = header_data_unit[1].data[0]
        # print("Shape of slit data", slit_1_data.shape)

        median_wavelength_data = np.nanmedian(slit_1_data[:, ::5], axis = 1) # median spectra for all wavelengths around every 5th slit
        # print("Median_wavelength_data", median_wavelength_data.shape, median_wavelength_data)

        threshold = np.nanpercentile(median_wavelength_data, 95) # 95th percentile of the median spectra values
        # print("threshold", threshold)
        wavelength_indicies = np.where(median_wavelength_data > threshold)[0] # gets the indicies of the median spectra is above the threshold
        # print("wavelength indicies", wavelength_indicies)

        asdf_path = next(Path(self.cfg.path_to_dkist_data).glob("*.asdf"))
        ds = dkist.load_dataset(asdf_path)
        selected_repeat_indices = getattr(self, "selected_raster_repeats", [0])
        if selected_repeat_indices is None:
            selected_repeat_indices = [0]

        # print(f'Dataset loaded from {asdf_path} with shape {ds[:, :, :, :].data.shape}')
        #TODO: figure out how to optimize getting data from ds
        dask_slices = None
        if ds.wcs.pixel_n_dim == 4:
            dask_slices = [ds[0, :, :, :].data] # load all slits, slit positions, and wavelenghths of the dataset across the first Stoke/Raster
        elif ds.wcs.pixel_n_dim == 5:
            dask_slices = [ds[0, rep, :, :, :].data for rep in selected_repeat_indices]
        else:
            dask_slices = [ds[:, :, :].data]

        processed_repeats = []
        for d_slice in dask_slices:
            # Check if wavelengths can be sliced contiguously(aka if they are consecutive)
            if len(wavelength_indicies) > 0 and np.all(np.diff(wavelength_indicies) == 1):
                s = slice(wavelength_indicies[0], wavelength_indicies[-1] + 1) #slice from first to last index
                selected_dask = d_slice[:, s, :]
            else:
                selected_dask = da.take(d_slice, wavelength_indicies, axis=1)

            # Average along wavelength axis inside Dask
            collapsed = da.nanmean(selected_dask, axis=1)
            processed_repeats.append(collapsed)

        # Concatenate along the slit dimension (axis=0) if multiple repeats
        final_dask = None
        if len(processed_repeats) > 1:
            final_dask = da.concatenate(processed_repeats, axis=0)
        else:
            final_dask = processed_repeats[0]

        # Trigger single parallel computation to NumPy
        self.cfg.log("Computing collapsed DKIST intensity map via Dask...")
        mean_data = final_dask.compute() #finally converts the lazy array to something useful

        return self.normalize(mean_data)
    
    def get_dkist_wavelengths2(self):
        """
        Returns a 2D spatial intensity map where each pixel contains the average intensity of the first 30 wavelengths.

        Returns:
        --------
        numpy.ndarray: A 2D array of the mean intensity values across the first 30 wavelengths.
        """
        asdf_path = next(Path(self.cfg.path_to_dkist_data).glob("*.asdf"))
        ds = dkist.load_dataset(asdf_path)

        data = None
        if ds.wcs.pixel_n_dim == 4:
            data = np.array(ds[0, :, :30, :].data)
        elif ds.wcs.pixel_n_dim == 5:
            data = np.array(ds[0, 0, :, :30, :].data)
        else:
            data = np.array(ds[:, :30, :].data)

        mean_data = np.nanmean(data, axis = 1)
        mean_data = self.normalize(mean_data)
        self.cfg.log("DKIST mean intensity map shape", mean_data.shape)
        return mean_data

    def get_dkist_headers(self):
        """
        Returns the 2 dictionaries of the fixed and changing keywords from the DKIST headers

        Returns:
        ---------
        fixed_keywords(dict): A dictionary of fixed keywords {key: value}
        changing_keywords(dict of lists): A dictionary of lists containing the changing keywords {key: [values]}
        selected_fits_files (list): A list of the selected stokes _I_ fits files from the selected raster repeats
        """
        fits_files = [x for x in sorted(os.listdir(self.cfg.path_to_dkist_data)) if '.fits' in x and '_I_' in x]
        self.cfg.log(f"Found {len(fits_files)} DKIST FITS files")
        
        header = self._read_header(fits_files[0])
        fixed_keywords = {
            "CDELT1": header["CDELT1"],
            "CDELT3": header["CDELT3"],
            "DNAXIS3": header["DNAXIS3"],
            "DNAXIS1": header["DNAXIS1"],
            "PC1_1": header["PC1_1"],
            "PC1_3": header["PC1_3"],
            "PC3_1": header["PC3_1"],
            "PC3_3": header["PC3_3"]
        }

        slits_per_repeat = int(header.get("nx", header.get("NX", header["DNAXIS3"])))
        total_files = len(fits_files)
        repeat_count = total_files // slits_per_repeat

        if repeat_count == 0:
            raise ValueError("No complete raster repeats were found in the DKIST FITS files")

        usable_file_count = repeat_count * slits_per_repeat
        if usable_file_count != total_files:
            self.cfg.log(
                f"Ignoring {total_files - usable_file_count} trailing FITS file(s) that do not form a complete repeat"
            )

        selected_repeat_indices = self._normalize_raster_repeat_selection(repeat_count)
        self.repeat_ranges = []
        selected_fits_files = []

        for repeat_index in selected_repeat_indices:
            repeat_start = repeat_index * slits_per_repeat
            repeat_end = repeat_start + slits_per_repeat
            selected_fits_files.extend(fits_files[repeat_start:repeat_end])
            self.repeat_ranges.append((len(selected_fits_files) - slits_per_repeat, len(selected_fits_files)))

        changing_keywords = {
            "CRVAL1": [],
            "CRVAL3": [],
            "CRPIX1": [],
            "CRPIX3": [],
            "DATE-AVG": []
        }

        for i in range(len(selected_fits_files)):
            header = self._read_header(selected_fits_files[i])
            changing_keywords["CRVAL1"].append(header["CRVAL1"])
            changing_keywords["CRVAL3"].append(header["CRVAL3"])
            changing_keywords["CRPIX1"].append(header["CRPIX1"])
            changing_keywords["CRPIX3"].append(header["CRPIX3"])
            changing_keywords["DATE-AVG"].append(header["DATE-AVG"])
        
        self.slits_per_repeat = slits_per_repeat
        self.repeat_count = repeat_count
        self.selected_raster_repeats = selected_repeat_indices

        return fixed_keywords, changing_keywords, selected_fits_files

    def _read_header(self, filename):
        """
        Reads the data-extension header of a DKIST FITS file. Image decompression support is
        disabled because translating compressed headers is slow and the WCS keywords are unaffected.
        """
        path = os.path.join(self.cfg.path_to_dkist_data, filename)
        with fits.open(path, disable_image_compression=True) as hdus:
            return hdus[1].header

    def load(self):
        """
        Main loading for the DataLoader class, fetching headers, building intensity maps, and loading HMI data.
        """

        self.cfg.log("Loading DKIST headers")
        self.fixed_keywords, self.changing_keywords, self.fits_files = self.get_dkist_headers()
        self.start_time, self.end_time = self.get_time(self.changing_keywords)
        self.cfg.log(f"DKIST time span: {self.start_time} to {self.end_time}")

        self.cfg.log("Building DKIST intensity map")
        self.intensities = self.get_dkist_wavelengths()

        if self.intensities.shape[0] != len(self.changing_keywords["DATE-AVG"]):
            raise ValueError(
                "DKIST intensity rows do not match the selected raster repeat headers: "
                f"intensities={self.intensities.shape[0]}, headers={len(self.changing_keywords['DATE-AVG'])}"
            )

        self.cfg.log("Loading HMI reference data")
        self.middle_hmix, self.middle_hmiy, self.middle_hmi_data, self.hmi_files = self.load_hmi(Time(self.start_time), Time(self.end_time))

        self.get_all_hmi_times(self.hmi_files)
        self.cfg.log("Data loading complete")

class Alignment:
    """
    Takes an instance of the Data class and interpolates the HMI data to the resolution / pixel grid of DKIST
    """

    def __init__(self, cfg: Config, data_loader: DataLoader):
        self.cfg = cfg
        self.data_loader = data_loader
        self._hmi_cache = OrderedDict()

    def _load_hmi_axes(self, hmi_files, i):
        """
        Faster version of get_hmi for internal use. The x and y coordinates are only computed along
        the first row and column (all that identify_relevant_hmi_data reads), with shapes (1, nx)
        and (ny, 1). The two most recently used frames are cached.
        """
        path = str(hmi_files[i])
        if path in self._hmi_cache:
            self._hmi_cache.move_to_end(path)
            return self._hmi_cache[path]

        hmi = map.Map(hmi_files[i])
        ny, nx = hmi.data.shape
        hmix = hmi.pixel_to_world(np.arange(nx) * u.pix, np.zeros(nx) * u.pix).Tx[None, :]
        hmiy = hmi.pixel_to_world(np.zeros(ny) * u.pix, np.arange(ny) * u.pix).Ty[:, None]

        frame = (hmix, hmiy, self.data_loader.normalize(hmi.data))
        self._hmi_cache[path] = frame
        if len(self._hmi_cache) > 2:
            self._hmi_cache.popitem(last=False)
        return frame

    def _nearest_hmi_indices(self, dates):
        """
        Vectorized find_nearest_hmi for a list of DKIST 'DATE-AVG' values.
        """
        hmi_times = Time(self.data_loader.hmi_times)
        reference = hmi_times[0]
        hmi_seconds = (hmi_times - reference).to_value(u.s)
        targets = (Time(list(dates)) - reference).to_value(u.s)

        idx = np.searchsorted(hmi_seconds, targets, side="left")
        before = np.clip(idx - 1, 0, len(hmi_seconds) - 1)
        after = np.clip(idx, 0, len(hmi_seconds) - 1)
        use_before = targets - hmi_seconds[before] <= hmi_seconds[after] - targets
        return np.where(use_before, before, after).tolist()

    def find_nearest_hmi(self, target, hmi_times):
        """
        Finds the index of the HMI image whose timestamp is closest to the target DKIST slit time.

        Parameters:
        -----------
        target (astropy.time.Time): The timestamp of a specific DKIST slit observation.
        hmi_times (list): A list of timestamps for all loaded HMI files.

        Returns:
        --------
        best (int): The index of the nearest HMI file in the list.
        """
        idx = bisect.bisect_left(hmi_times, target)
        if idx == 0:
            best = 0
        elif idx == len(hmi_times):
            best = idx - 1
        else:
            before, after = hmi_times[idx - 1], hmi_times[idx]
            best = idx - 1 if (target - before) <= (after - target) else idx
        return best
    
    def get_hmi(self, hmi_files, i):
        """
        Loads a specific HMI map by its index, extracts its spatial coordinates, and normalizes its intensity data.

        Parameters:
        -----------
        hmi_files (list): A list of paths to the HMI FITS files.
        i (int): The index of the specific HMI file to load.

        Returns:
        --------
        hmix (numpy.ndarray): The x coordinates of the HMI data.
        hmiy (numpy.ndarray): The y coordinates of the HMI data.
        hmi_data (numpy.ndarray): The normalized intensity data of the HMI map.
        """

        hmi = map.Map(hmi_files[i])

        coordinates = map.all_coordinates_from_map(hmi)

        hmix = coordinates.Tx
        hmiy = coordinates.Ty
        
        hmi_data = hmi.data

        hmi_data = self.data_loader.normalize(hmi_data)

        return hmix, hmiy, hmi_data
    
    def construct_dkist_coords(self, fixed_keywords, changing_keywords, parameters = (0, 0, 0, 0, 0, 0)):
        """
        This function constructs the default coordinates of the DKIST data from the fits files. 
        It returns a 3D array of the coordinates, with shape (nx, ny, 2), where nx is the number of slits, ny is the number of pixels along the slit, and 2 is for the x and y coordinates.
        
        Parameters:
        -----------
        fixed_keywords (dict): a dictionary of the fixed keywords from the DKIST headers, with keys 'CDELT1', 'CDELT3', 'PC1_1', 'PC1_3', 'PC3_1', 'PC3_3', 'DNAXIS3', and 'DNAXIS1'.
        changing_keywords (dict): a dictionary of the changing keywords from the DKIST headers, with keys 'CRVAL1', 'CRVAL3', 'CRPIX1', 'CRPIX3', and 'DATE-AVG'. Each key maps to a list of values, one for each slit.
        parameters (tuple): a tuple of 6 parameters (crval1_shift, crval3_shift, pc1_1_shift, pc3_1_shift, pc1_3_shift, pc3_3_shift)

        Returns:
        --------
        coords_new (numpy.ndarray): a 3D array of the coordinates, with shape (nx, ny, 2), where nx is the number of slits, ny is the number of pixels along the slit, and 2 is for the x and y coordinates.
        """

        # TODO: pci_j's should be constrained so that the transformation matrix is invertable -> physically meaningful. We should switch to dx, dy, and rotation angles instead of directly manipulating the pci_j's.
        crval1_shift, crval3_shift, pc1_1_shift, pc3_1_shift, pc1_3_shift, pc3_3_shift = parameters

        cdelt1 = fixed_keywords['CDELT1']
        cdelt3 = fixed_keywords['CDELT3']

        pc1_1 = fixed_keywords['PC1_1'] + pc1_1_shift
        pc1_3 = fixed_keywords['PC1_3'] + pc1_3_shift
        pc3_1 = fixed_keywords['PC3_1'] + pc3_1_shift
        pc3_3 = fixed_keywords['PC3_3'] + pc3_3_shift

        nx = len(changing_keywords["CRVAL1"])

        ny = fixed_keywords['DNAXIS1']

        coords = np.zeros((nx, ny, 2))

        i = np.ones(nx)[:, None]

        j = np.arange(ny)[None, :] + 1

        crval1 = np.asarray(changing_keywords["CRVAL1"])[:, None] + crval1_shift
        crval3 = np.asarray(changing_keywords["CRVAL3"])[:, None] + crval3_shift
        crpix1 = np.asarray(changing_keywords["CRPIX1"])[:, None]
        crpix3 = np.asarray(changing_keywords["CRPIX3"])[:, None]

        x = crval3 + cdelt3 * (pc3_3 * (i - crpix3) + pc3_1 * (j - crpix1))

        y = crval1 + cdelt1 * (pc1_3 * (i - crpix3) + pc1_1 * (j - crpix1))

        coords[:, :, 0] = x
        coords[:, :, 1] = y

        return coords
    
    def identify_relevant_hmi_data(self, coords, hmix, hmiy, hmi_data, delta = 20):
        """
        This function identifies the relevant HMI data that overlaps with the DKIST data, with a buffer of delta arcseconds on each side. 
        It returns the x and y coordinates of the relevant HMI data, as well as the normalized intensity data.
        
        Parameters:
        -----------
        coords_new (numpy.ndarray): a 3D array of the coordinates of the DKIST data, with shape (nx, ny, 2), where nx is the number of slits, ny is the number of pixels along the slit, and 2 is for the x and y coordinates.
        hmix (numpy.ndarray): the x coordinates of the HMI data.
        hmiy (numpy.ndarray): the y coordinates of the HMI data.
        hmi_data (numpy.ndarray): the intensity data of the HMI data.
        delta (float): the buffer in arcseconds to add to the DKIST data when identifying the relevant HMI data. Default is 20 arcseconds.
        
        Returns:
        --------
        relevant_hmix (numpy.ndarray): the x coordinates of the relevant HMI data.
        relevant_hmiy (numpy.ndarray): the y coordinates of the relevant HMI data.
        relevant_hmi_data (numpy.ndarray): the intensity data of the relevant HMI data.
        """
        # construct a box of HMI coordinates and data around the DKIST data, with a buffer of delta arcseconds on each side. 
        relevant_hmix_indices = sorted([np.argmin(np.abs(np.min(coords[:, :, 0]) - delta - hmix[0, :].value)), np.argmin(np.abs(np.max(coords[:, :, 0]) + delta - hmix[0, :].value))])
        relevant_hmiy_indices = sorted([np.argmin(np.abs(np.min(coords[:, :, 1]) - delta - hmiy[:, 0].value)), np.argmin(np.abs(np.max(coords[:, :, 1]) + delta - hmiy[:, 0].value))])

        # crop the x and y coordinates of the HMI data to the relevant coordinates. Note that the HMI data is transposed because the x and y coordinates are in the opposite order of the data array.
        relevant_hmix = hmix[0, relevant_hmix_indices[0]:relevant_hmix_indices[1]].value
        relevant_hmiy = hmiy[relevant_hmiy_indices[0]:relevant_hmiy_indices[1], 0].value

        # crop the HMI data to the relevant coordinates. Note that the HMI data is transposed because the x and y coordinates are in the opposite order of the data array.
        relevant_hmi_data= hmi_data.T[relevant_hmix_indices[0]:relevant_hmix_indices[1], relevant_hmiy_indices[0]:relevant_hmiy_indices[1]].T
        relevant_hmi_data = self.data_loader.normalize(relevant_hmi_data)

        return relevant_hmix, relevant_hmiy, relevant_hmi_data
    
    def construct_interpolator(self, relevant_hmix, relevant_hmiy, relevant_hmi_data):
        """
        This function constructs a RegularGridInterpolator object from the relevant HMI data. It returns the interpolator object.

        Parameters:
        -----------
        relevant_hmix (numpy.ndarray): the x coordinates of the relevant HMI data.
        relevant_hmiy (numpy.ndarray): the y coordinates of the relevant HMI data.
        relevant_hmi_data (numpy.ndarray): the intensity data of the relevant HMI data.

        Returns:
        --------
        interpolator (scipy.interpolate.RegularGridInterpolator): a RegularGridInterpolator object that can be used to interpolate the relevant HMI data onto any set of coordinates.
        """

        interpolator = interp.RegularGridInterpolator(
            (relevant_hmiy, relevant_hmix),
            relevant_hmi_data, 
            method='cubic',
            bounds_error=False, 
            fill_value=np.nan
        )

        return interpolator
        

    def interpolate_hmi_to_coords(self, interpolator, coords):
        """
        Interpolates the HMI reference data onto a given set of DKIST spatial coordinates.

        Parameters:
        -----------
        interpolator (scipy.interpolate.RegularGridInterpolator): The HMI grid interpolator object.
        coords (numpy.ndarray): A 3D array of DKIST coordinates with shape (nx, ny, 2).

        Returns:
        --------
        numpy.ndarray: A 2D array of interpolated HMI data matching the DKIST grid shape.
        """
        HMI_interpolated_to_coords = interpolator((coords[:, :, 1], coords[:, :, 0]))

        return HMI_interpolated_to_coords

    def grid_search(self, coords, intensities, relevant_hmix, relevant_hmiy, relevant_hmi_data, dx, dy):
        """
        This function interpolates the DKIST data onto the relevant HMI rectilinear grid.
        It then slides the interpolated & rectilinearly gridded DKIST data across the relevant HMI data and calculated the cross-correlation at each position. 
        It returns the max cross-correlation value and the corresponding CRVAL1 and CRVAL3 shifts that produced the max cross-correlation value.
        It vectorizes the sliding operation to avoid for loops and speed up the calculation. 

        Parameters:
        -----------
        coords (numpy.ndarray): a 3D array of the coordinates of the DKIST data, with shape (nx, ny, 2), where nx is the number of slits, ny is the number of pixels along the slit, and 2 is for the x and y coordinates.
        intensities (numpy.ndarray): a 2D array of the mean intensity values across the wavelength samples above the threshold of 95th percentile, with shape (nx, ny), where nx is the number of slits and ny is the number of pixels along the slit.
        relevant_hmix (numpy.ndarray): the x coordinates of the relevant HMI data.
        relevant_hmiy (numpy.ndarray): the y coordinates of the relevant HMI data.
        dx (float): the maximum CRVAL3 shift to search over, in arcseconds.
        dy (float): the maximum CRVAL1 shift to search over, in arcseconds.

        Returns:
        --------
        max_correlation (float): the maximum cross-correlation value.
        best_dx (float): the x shift that produced the maximum cross-correlation.
        best_dy (float): the y shift that produced the maximum cross-correlation.
        """


        hmi_x_1d = relevant_hmix[:min(len(relevant_hmix), len(relevant_hmiy))]
        hmi_y_1d = relevant_hmiy[:min(len(relevant_hmix), len(relevant_hmiy))]

        hmi_x_2d, hmi_y_2d = np.meshgrid(hmi_x_1d, hmi_y_1d)

        # Keep only finite samples that can influence the result of the triangulation
        used = self._select_interpolation_samples(coords, intensities, hmi_x_1d, hmi_y_1d)

        interpolated_dkist = interp.griddata(
            points=coords[used],
            values=intensities[used],
            xi=(hmi_x_2d, hmi_y_2d),
            method="linear",
            fill_value=np.nan,
        )

        crval1_shifts = np.linspace(-dy, dy, int(2*dy/0.5) + 1)
        crval3_shifts = np.linspace(-dx, dx, int(2*dx/0.5) + 1)

        hmi_on_grid = relevant_hmi_data[:len(hmi_y_1d), :len(hmi_x_1d)]
        dkist_on_grid = interpolated_dkist

        if dkist_on_grid.shape != hmi_on_grid.shape:
            raise ValueError(f"Shape mismatch: DKIST {dkist_on_grid.shape} vs HMI {hmi_on_grid.shape}")

        # Convert arcsec shifts to integer pixel shifts so no interpolation is done.
        # Positive CRVAL3 shift -> +x (columns). Positive CRVAL1 shift -> +y (rows).
        dx_arcsec = float(np.nanmedian(np.diff(hmi_x_1d)))
        dy_arcsec = float(np.nanmedian(np.diff(hmi_y_1d)))

        x_pix_shifts = np.rint(np.asarray(crval3_shifts) / dx_arcsec).astype(int)  # columns
        y_pix_shifts = np.rint(np.asarray(crval1_shifts) / dy_arcsec).astype(int)  # rows

        # Output correlation grid: rows correspond to crval1_shifts, cols to crval3_shifts
        correlations = self._shifted_correlations(hmi_on_grid, dkist_on_grid, y_pix_shifts, x_pix_shifts)

        # Optional: locate best shift in your requested grids
        best_idx = np.unravel_index(np.nanargmax(correlations), correlations.shape)
        best_crval1 = crval1_shifts[best_idx[0]]
        best_crval3 = crval3_shifts[best_idx[1]]

        return correlations[best_idx], best_crval1, best_crval3

    def _select_interpolation_samples(self, coords, intensities, grid_x, grid_y):
        """
        Returns a mask of the DKIST samples needed to linearly interpolate onto the (much coarser)
        HMI grid. A grid node only depends on the Delaunay triangle around it, so samples far from
        every node can be dropped before triangulating. Samples on the edge of the data or of a gap
        are always kept, so the convex hull and any triangles spanning gaps are preserved.
        """
        valid = np.isfinite(coords).all(axis=-1) & np.isfinite(intensities)

        # Typical separation of neighboring samples along the slit and between slits
        spacings = []
        for axis in (0, 1):
            if coords.shape[axis] > 1:
                step = np.linalg.norm(np.diff(coords, axis=axis), axis=-1)
                spacings.append(np.nanpercentile(step, 99))
        radius = 2 * max(spacings, default=np.inf)

        grid_step = min(np.median(np.abs(np.diff(grid_x))), np.median(np.abs(np.diff(grid_y))))
        if not radius < 0.5 * grid_step:
            return valid

        offsets_squared = 0
        for axis, grid in enumerate((grid_x, grid_y)):
            nodes = np.sort(grid)
            values = coords[..., axis]
            idx = np.clip(np.searchsorted(nodes, values), 1, len(nodes) - 1)
            offset = np.minimum(np.abs(values - nodes[idx - 1]), np.abs(values - nodes[idx]))
            offsets_squared = offsets_squared + offset ** 2

        edges = valid & ~ndimage.binary_erosion(valid)
        return valid & ((offsets_squared <= radius ** 2) | edges)

    def _shifted_correlations(self, hmi, dkist, y_shifts, x_shifts):
        """
        Pearson correlation between hmi[r, c] and dkist[r - sy, c - sx] over the finite, overlapping
        pixels, for every (sy, sx) pair of integer shifts. All of the required sums are
        cross-correlations, so they are evaluated for every shift at once with FFTs.
        """
        shape = [
            fft.next_fast_len(size + int(np.max(np.abs(shifts))), real=True)
            for size, shifts in zip(hmi.shape, (y_shifts, x_shifts))
        ]
        lags = np.ix_(y_shifts % shape[0], x_shifts % shape[1])

        def transform(image):
            mask = np.isfinite(image)
            # Removing the mean does not change the correlation but reduces round-off error
            filled = np.where(mask, image - np.mean(image[mask]), 0.0)
            return [fft.rfft2(term, shape) for term in (mask.astype(float), filled, filled ** 2)]

        def cross(a, b):
            return fft.irfft2(a * np.conj(b), shape)[lags]

        h_mask, h, h_squared = transform(hmi)
        d_mask, d, d_squared = transform(dkist)

        n = np.rint(cross(h_mask, d_mask))
        sum_x = cross(h_mask, d)
        sum_y = cross(h, d_mask)
        sum_xx = cross(h_mask, d_squared)
        sum_yy = cross(h_squared, d_mask)

        with np.errstate(divide="ignore", invalid="ignore"):
            cov_num = cross(h, d) - sum_x * sum_y / n
            var_x = sum_xx - sum_x ** 2 / n
            var_y = sum_yy - sum_y ** 2 / n
            corr = cov_num / np.sqrt(var_x * var_y)

        # Variances at the round-off level belong to constant overlaps, which have no correlation
        good = (n > 2) & (var_x > 1e-9) & (var_y > 1e-9)
        return np.where(good, corr, np.nan)
            
    def loss_function(
        self,
        parameters,
        changing_keywords,
        data_numpy,
        interpolator,
        reference_parameters=None
    ):
        """
        Calculates the alignment loss (negative Pearson correlation) between interpolated HMI data and DKIST data.

        Parameters:
        -----------
        parameters (tuple/list): The current coordinate transformation parameters being evaluated.
        changing_keywords (dict): The changing header keywords for the current subset of slits.
        data_numpy (numpy.ndarray): The DKIST intensity data array.
        interpolator (scipy.interpolate.RegularGridInterpolator): The HMI interpolator object.
        reference_parameters (tuple/list, optional): Optional reference parameters used for regularization penalties.

        Returns:
        --------
        float: The calculated loss value (lower values indicate better alignment).
        """

        coords_new = self.construct_dkist_coords(self.data_loader.fixed_keywords, changing_keywords, parameters)

        HMI_interpolated_to_coords = self.interpolate_hmi_to_coords(interpolator, coords_new)

        x = HMI_interpolated_to_coords
        y = data_numpy

        mask = np.isfinite(x) & np.isfinite(y)

        xv = x[mask]
        yv = y[mask]

        if xv.size < 50:
            return 1.0

        x_low, x_high = np.percentile(xv, [1.0, 99.0])
        y_low, y_high = np.percentile(yv, [1.0, 99.0])

        xv = np.clip(xv, x_low, x_high)
        yv = np.clip(yv, y_low, y_high)

        xv = xv - np.median(xv)
        yv = yv - np.median(yv)

        denom = np.sqrt(np.sum(xv * xv) * np.sum(yv * yv))

        if not np.isfinite(denom) or denom <= 0:
            return 1.0

        corr = np.sum(xv * yv) / denom
        corr = float(np.clip(corr, -1.0, 1.0))

        loss = -corr

        # Regularization term
        if reference_parameters is not None:
            regularization_weight = 0.1
            parameter_penalty = np.sum((np.asarray(parameters) - np.asarray(reference_parameters)) ** 2)
            loss += regularization_weight * parameter_penalty

        return loss

    
    def alignment_main(
        self,
        initial_guess,
        bounds,
        return_slit_fitted_parameters=False,
        save_slit_fitted_parameters_path=None,
    ):
        """
        The main method for the Alignment class, combining rough grid search and slit-by-slit(or block-by-block) optimization.

        Parameters:
        -----------
        initial_guess (tuple): Initial guess for the coordinate transformation parameters.
        bounds (list): A list of boundary tuples for each parameter.
        return_slit_fitted_parameters (bool, optional): If True, returns fitted parameters for every slit. Default is False.
        save_slit_fitted_parameters_path (str, optional): File path to save the resulting parameters as a .npy file. Default is None.

        Returns:
        --------
        best_parameters (tuple): The best-fit parameters after optimization.
        result (bool): Success status of the optimization.
        final_coordinates (numpy.ndarray): The final DKIST coordinates after alignment.
        """
        # self.data_loader.hmi_times is already populated by DataLoader's constructor.
        middle_image_time = self.data_loader.hmi_times[len(self.data_loader.hmi_times)//2]
        middle_hmi_idx = self.find_nearest_hmi(middle_image_time, self.data_loader.hmi_times)
        hmix, hmiy, hmi_data = self._load_hmi_axes(self.data_loader.hmi_files, middle_hmi_idx)

        if not self.cfg.grid_search:
            best_parameters, result, loss_value = self.align(initial_guess, bounds, self.data_loader.changing_keywords, self.data_loader.intensities, hmix, hmiy, hmi_data)
        else:
            initial_coordinates = self.construct_dkist_coords(self.data_loader.fixed_keywords, self.data_loader.changing_keywords, initial_guess)
            relevant_hmix, relevant_hmiy, relevant_hmi_data = self.identify_relevant_hmi_data(initial_coordinates, hmix, hmiy, hmi_data)
            self.cfg.log("Performing grid search for initial alignment")

            max_correlation, best_crval1_offset, best_crval3_offset = self.grid_search(initial_coordinates, self.data_loader.intensities, relevant_hmix, relevant_hmiy, relevant_hmi_data, dx=30, dy=30)
            result = True

            best_crval1 = initial_guess[0] + best_crval1_offset
            best_crval3 = initial_guess[1] + best_crval3_offset

            self.cfg.log(50 * '-')
            self.cfg.log("Best CRVAL1 shift:", best_crval1, "arcsec")
            self.cfg.log("Best CRVAL3 shift:", best_crval3, "arcsec")
            self.cfg.log(50 * '-')

            best_parameters = (best_crval1, best_crval3, initial_guess[2], initial_guess[3], initial_guess[4], initial_guess[5])

        crval_delta = 3
        pc_delta = 0

        bounds = [(best_parameters[0] - crval_delta, best_parameters[0] + crval_delta), (best_parameters[1] - crval_delta, best_parameters[1] + crval_delta), (best_parameters[2] - pc_delta, best_parameters[2] + pc_delta), (best_parameters[3] - pc_delta, best_parameters[3] + pc_delta), (best_parameters[4] - pc_delta, best_parameters[4] + pc_delta), (best_parameters[5] - pc_delta, best_parameters[5] + pc_delta)]
         
        self.cfg.log("Aligning by slits")
        slit_by_slit_result = self.align_slit_by_slit(
            best_parameters,
            bounds,
            return_fitted_parameters=return_slit_fitted_parameters,
            save_fitted_parameters_path=save_slit_fitted_parameters_path,
        )

        if return_slit_fitted_parameters:
            final_coordinates, slit_fitted_parameters, slit_fitted_losses = slit_by_slit_result
            self.cfg.log("Final coordinates, slit-by-slit parameters, and losses determined")
            return best_parameters, result, final_coordinates, slit_fitted_parameters, slit_fitted_losses

        final_coordinates = slit_by_slit_result
        self.cfg.log("Final coordinates determined")
        return best_parameters, result, final_coordinates
    
    def align(
        self,
        initial_guess,
        bounds,
        changing_keywords,
        intensities,
        hmix,
        hmiy,
        hmi_data,
        delta=20,
        interpolator=None,
        reference_parameters=None
    ):
        """
        Runs a numerical optimization algorithm (Powell method) to minimize alignment loss for a set of slits.

        Parameters:
        -----------
        initial_guess (tuple): Starting parameter values for the optimization algorithm.
        bounds (list): Allowed search boundaries for each parameter.
        changing_keywords (dict): Header keywords for the active slits.
        intensities (numpy.ndarray): DKIST intensity array for the active slits.
        hmix, hmiy, hmi_data (numpy.ndarray): HMI coordinate and intensity arrays.
        delta (float, optional): Padding buffer in arcseconds around the DKIST footprint. Default is 20.
        interpolator (RegularGridInterpolator, optional): Pre-built HMI interpolator. Default is None.
        reference_parameters (list, optional): Reference parameters for regularization. Default is None.

        Returns:
        --------
        best_parameters (tuple): The optimized parameters after alignment.
        result.success (bool): Success status of the optimization.
        result.fun (float): The final loss value after optimization.
        """
        self.cfg.log(f"Running optimization with initial guess: {np.array(initial_guess)}")

        if interpolator is None:
            initial_coordinates = self.construct_dkist_coords(self.data_loader.fixed_keywords, changing_keywords, initial_guess)

            relevant_hmix, relevant_hmiy, relevant_hmi_data = self.identify_relevant_hmi_data(
                initial_coordinates,
                hmix,
                hmiy,
                hmi_data,
                delta,
            )

            interpolator = self.construct_interpolator(relevant_hmix, relevant_hmiy, relevant_hmi_data)

        # Powell repeats evaluations (notably along parameters whose bounds have zero width)
        losses = {}

        def cached_loss(parameters):
            key = parameters.tobytes()
            if key not in losses:
                losses[key] = self.loss_function(
                    parameters, changing_keywords, intensities, interpolator, reference_parameters
                )
            return losses[key]

        result = opt.minimize(
            cached_loss,
            initial_guess,
            bounds=bounds,
            method='Powell',
            options={'maxiter': 200, 'disp': self.cfg.verbose},
        )

        best_parameters = result.x

        self.cfg.log(f"Optimization success={result.success}, best parameters={best_parameters}, loss={result.fun}")

        return best_parameters, result.success, result.fun

    def align_slit_by_slit(
        self,
        initial_guess,
        bounds,
        return_fitted_parameters=False,
        save_fitted_parameters_path=None,
    ):
        """
        Aligns the DKIST raster scan one slit (or block of slits) at a time to account for temporal drift.

        Parameters:
        -----------
        initial_guess (tuple): Starting parameter values for the optimization.
        bounds (list): Parameter search boundaries.
        return_fitted_parameters (bool, optional): If True, returns arrays of fitted parameters per slit. Default is False.
        save_fitted_parameters_path (str, optional): File path to save slit-by-slit parameters. Default is None.

        Returns:
        --------
        final_coordinates (numpy.ndarray or tuple): Final aligned coordinates across all slits (and optional fitted parameters/losses).
        """

        ny = self.data_loader.fixed_keywords['DNAXIS1']
        repeat_ranges = getattr(self.data_loader, "repeat_ranges", None)
        if not repeat_ranges:
            repeat_ranges = [(0, len(self.data_loader.changing_keywords["DATE-AVG"]))]

        total_slits = sum(end - start for start, end in repeat_ranges)
        final_coordinates = np.zeros((total_slits, ny, 2))

        fitted_parameters = None
        fitted_losses = None
        if return_fitted_parameters or save_fitted_parameters_path is not None:
            fitted_parameters = np.zeros((total_slits, len(initial_guess)))
            fitted_losses = np.zeros(total_slits)

        for repeat_number, (repeat_start, repeat_end) in enumerate(repeat_ranges):
            repeat_nx = repeat_end - repeat_start
            self.cfg.log(
                f"Aligning raster repeat {repeat_number + 1}/{len(repeat_ranges)} with {repeat_nx} slits"
            )

            current_hmi_image_index = None
            hmix = None
            hmiy = None
            hmi_data = None
            current_interpolator = None

            hmi_indices = self._nearest_hmi_indices(
                self.data_loader.changing_keywords["DATE-AVG"][repeat_start:repeat_end]
            )

            self.cfg.log(f"Using {len(np.unique(hmi_indices))} unique HMI frames for repeat {repeat_number + 1}")

            global_best = np.array(initial_guess, dtype=float)
            last_best = global_best.copy()

            # TODO Split in to a helper function and two for loops
            start, mid, end = 0, repeat_nx//2, repeat_nx

            for local_i in chain(range(mid, end), range(mid - 1, start - 1, -1)): 
                if local_i == mid-1:
                    last_best = global_best.copy()

                global_i = repeat_start + local_i
                slit_keywords = {key: [values[global_i]] for key, values in self.data_loader.changing_keywords.items()}
                slit_intensities = self.data_loader.intensities[global_i:global_i + 1, :]

                if (local_i == 0 or local_i == repeat_nx - 1 or local_i % max(1, repeat_nx // 10) == 0):
                    self.cfg.log(f"Processing slit {local_i + 1}/{repeat_nx} in repeat {repeat_number + 1}")

                best_hmi_index = hmi_indices[local_i]

                if best_hmi_index != current_hmi_image_index:
                    current_hmi_image_index = best_hmi_index

                    self.cfg.log(f"Switching to HMI image index {current_hmi_image_index}")

                    hmix, hmiy, hmi_data = self._load_hmi_axes(self.data_loader.hmi_files, current_hmi_image_index)

                    block_end = local_i + 1
                    while block_end < repeat_nx and hmi_indices[block_end] == current_hmi_image_index:
                        block_end += 1

                    block_keywords = {
                        key: values[repeat_start + local_i:repeat_start + block_end]
                        for key, values in self.data_loader.changing_keywords.items()
                    }

                    reference_coordinates = self.construct_dkist_coords(
                        self.data_loader.fixed_keywords,
                        block_keywords,
                        last_best,
                    )

                    relevant_hmix, relevant_hmiy, relevant_hmi_data = self.identify_relevant_hmi_data(
                        reference_coordinates,
                        hmix,
                        hmiy,
                        hmi_data,
                        delta=20,
                    )

                    current_interpolator = self.construct_interpolator(relevant_hmix, relevant_hmiy, relevant_hmi_data)

                best_parameters, result, loss_value = self.align(
                    last_best,
                    bounds,
                    slit_keywords,
                    slit_intensities,
                    hmix,
                    hmiy,
                    hmi_data,
                    delta=20,
                    interpolator=current_interpolator,
                    reference_parameters=last_best,
                )

                if fitted_parameters is not None:
                    fitted_parameters[local_i] = best_parameters
                if fitted_losses is not None:
                    fitted_losses[local_i] = loss_value

                coords = self.construct_dkist_coords(self.data_loader.fixed_keywords, slit_keywords, best_parameters)
                final_coordinates[local_i] = coords[0]

                last_best = np.array(best_parameters, dtype=float)
                local_i += 1

        if save_fitted_parameters_path is not None and fitted_parameters is not None:
            np.save(save_fitted_parameters_path, fitted_parameters)
            self.cfg.log(f"Saved slit-by-slit fitted parameters to {save_fitted_parameters_path}")

            save_fitted_parameters_path = Path(save_fitted_parameters_path)
            losses_path = save_fitted_parameters_path.with_name(
                f"{save_fitted_parameters_path.stem}_losses{save_fitted_parameters_path.suffix}"
            )
            np.save(losses_path, fitted_losses)
            self.cfg.log(f"Saved slit-by-slit fitted losses to {losses_path}")

        if return_fitted_parameters:
            return final_coordinates, fitted_parameters, fitted_losses

        return final_coordinates

    def _process_synthetic_hmi_block(self, start, end, hmi_index, coords, delta):
        """
        Builds a synthetic HMI image sampled precisely on a DKIST coordinate grid, matching each slit's timestamp.

        Parameters:
        -----------
        coords (numpy.ndarray): DKIST spatial coordinates with shape (nx, ny, 2).
        hmi_indices (list[int], optional): Specific HMI frame index to use for each slit. Default is None.
        delta (float, optional): Padding buffer in arcseconds when cropping HMI data. Default is 20.

        Returns:
        --------
        numpy.ndarray: 2d HMI array interpolated to DKIST coordinates' scale
        """
        hmix, hmiy, hmi_data = self._load_hmi_axes(self.data_loader.hmi_files, hmi_index)

        block_coords = coords[start:end]

        relevant_hmix, relevant_hmiy, relevant_hmi_data = self.identify_relevant_hmi_data(
            block_coords,
            hmix,
            hmiy,
            hmi_data,
            delta=delta,
        )

        interpolator = self.construct_interpolator(relevant_hmix, relevant_hmiy, relevant_hmi_data)

        return self.interpolate_hmi_to_coords(interpolator, block_coords)

    def build_synthetic_hmi_on_coords(self, coords, hmi_indices=None, delta=20):
        """
        Builds a synthetic HMI image sampled on a DKIST coordinate grid.
        Each slit uses the nearest-in-time HMI frame, matching the slit-by-slit
        alignment strategy.

        Parameters:
        -----------
        coords (numpy.ndarray): DKIST coordinates with shape (nx, ny, 2).
        hmi_indices (list[int] | None): Optional nearest HMI index for each slit.
        delta (float): Padding (arcsec) when cropping HMI data for interpolation.

        Returns:
        --------
        synthetic_hmi (numpy.ndarray): HMI intensity sampled on coords, shape (nx, ny).
        hmi_indices (list[int]): HMI index used for each slit.
        """
        nx = coords.shape[0]
        synthetic_hmi = np.full((coords.shape[0], coords.shape[1]), np.nan, dtype=float)

        compute_indices = hmi_indices is None
        if compute_indices:
            hmi_indices = self._nearest_hmi_indices(
                self.data_loader.changing_keywords["DATE-AVG"][:nx]
            )

        current_hmi_image_index = None
        start = 0

        for i in range(nx):
            best_hmi_index = hmi_indices[i]

            if best_hmi_index != current_hmi_image_index and i != start:
                synthetic_hmi[start:i] = self._process_synthetic_hmi_block(
                    start, i, current_hmi_image_index, coords, delta
                )
                start = i

            current_hmi_image_index = best_hmi_index

        synthetic_hmi[start:nx] = self._process_synthetic_hmi_block(
            start, nx, current_hmi_image_index, coords, delta
        )

        return synthetic_hmi, hmi_indices
    
    def _process_block(self, start, end, hmi_index, last_best, bounds):
        """
        Aligns a continuous subset (block) of DKIST slits against a single HMI frame.

        Parameters:
        -----------
        start (int): The starting slit index for the block.
        end (int): The ending slit index for the block (exclusive).
        hmi_index (int): The index of the HMI reference image to align against.
        last_best (tuple or list): Initial parameter guess from the previously aligned block.
        bounds (list): Allowed search boundaries for each alignment parameter.

        Returns:
        --------
        best_parameters (tuple): The optimized parameters for the current block.
        coords (numpy.ndarray): The final DKIST coordinates for the current block after alignment.
        """
        hmix, hmiy, hmi_data = self._load_hmi_axes(self.data_loader.hmi_files, hmi_index)

        block_keywords = {
            key: values[start:end] for key, values in self.data_loader.changing_keywords.items()
        }
        block_intensities = self.data_loader.intensities[start:end, :]

        best_parameters, result, loss_value = self.align(
            last_best, bounds, block_keywords, block_intensities,
            hmix, hmiy, hmi_data, delta=20
        )

        coords = self.construct_dkist_coords(
            self.data_loader.fixed_keywords, block_keywords, best_parameters
        )
 
        return best_parameters, coords


    def align_by_blocks(
            self,
            initial_guess,
            bounds,
            return_fitted_parameters=False,
            save_fitted_parameters_path=None,
        ):
        """
        Aligns DKIST slits in blocks grouped by their nearest HMI reference frame.

        Parameters:
        -----------
        initial_guess (tuple or list): Initial parameter guess to seed the optimization.
        bounds (list): Allowed search boundaries for each alignment parameter.
        return_fitted_parameters (bool, optional): If True, returns the fitted parameters for all slits. Default is False.
        save_fitted_parameters_path (str, optional): File path to save the fitted parameters as a .npy file. Default is None.

        Returns:
        --------
        final_coordinates (numpy.ndarray): The final reconstructed coordinates across all slits with shape (nx, ny, 2), optionally accompanied by the fitted parameters array if return_fitted_parameters is True.
        """
        nx = self.data_loader.fixed_keywords['DNAXIS3']
        ny = self.data_loader.fixed_keywords['DNAXIS1']

        final_coordinates = np.zeros((nx, ny, 2))

        fitted_parameters = None
        if return_fitted_parameters or save_fitted_parameters_path is not None:
            fitted_parameters = np.zeros((nx, len(initial_guess)))

        current_hmi_image_index = None
        last_best = initial_guess
        start = 0
        hmi_indices = self._nearest_hmi_indices(self.data_loader.changing_keywords["DATE-AVG"][:nx])

        for i in range(nx):
            best_hmi_index = hmi_indices[i]

            if best_hmi_index != current_hmi_image_index and i != start:
                best_parameters, coords = self._process_block(
                    start, i, current_hmi_image_index, last_best, bounds
                )
                last_best = best_parameters
                final_coordinates[start:i] = coords

                if fitted_parameters is not None:
                    fitted_parameters[start:i] = best_parameters

                start = i

            current_hmi_image_index = best_hmi_index

        best_parameters, coords = self._process_block(
            start, nx, current_hmi_image_index, last_best, bounds
        )
        final_coordinates[start:nx] = coords

        if fitted_parameters is not None:
            fitted_parameters[start:nx] = best_parameters

        if save_fitted_parameters_path is not None and fitted_parameters is not None:
            np.save(save_fitted_parameters_path, fitted_parameters)
            self.cfg.log(f"Saved block fitted parameters to {save_fitted_parameters_path}")

        if return_fitted_parameters:
            return final_coordinates, fitted_parameters

        return final_coordinates


class Plot:
    "Class for plotting all the data and results from the alignment process."
    def __init__(self, cfg:Config, loader: DataLoader, alignment: Alignment):
        """
        Initializes the plotter with configuration, data loader, and alignment instances.

        Parameters:
        -----------
        cfg (Config): Configuration settings instance.
        loader (DataLoader): Loaded dataset instance.
        alignment (Alignment): Alignment processing instance.
        """
        self.cfg = cfg
        self.loader = loader
        self.alignment = alignment

    def _prepare_visualization_data(self, original_coords, final_coords, best_params, use_syntheic_hmi_viz):
        """
        Precomputes the background HMI reference image and synthetic HMI datasets
        used for plotting comparisons before and after alignment.

        Parameters:
        -----------
        original_coords (numpy.ndarray): 3D array of initial unaligned DKIST coordinates,
            with shape (nx, ny, 2).
        final_coords (numpy.ndarray): 3D array of final aligned DKIST coordinates,
            with shape (nx, ny, 2).
        best_params (tuple or list): The optimal transformation parameters determined
            by the alignment optimization.
        use_syntheic_hmi_viz (bool): If True, samples time-matched synthetic HMI frames
            for each slit; if False, uses a single static middle-frame HMI image.

        Returns:
        --------
        tuple: A tuple containing:
            - hmi_background (tuple): (relevant_hmix, relevant_hmiy, relevant_hmi_data)
              representing the cropped static background HMI frame and coordinates.
            - synthetic_original (numpy.ndarray): HMI intensity values interpolated onto
              the unaligned DKIST coordinates.
            - synthetic_final (numpy.ndarray): HMI intensity values interpolated onto
              the aligned DKIST coordinates.
        """
        coords_new = self.alignment.construct_dkist_coords(self.loader.fixed_keywords, self.loader.changing_keywords, best_params)

        middle_image_time = self.loader.hmi_times[len(self.loader.hmi_times)//2]
        best_id = self.alignment.find_nearest_hmi(middle_image_time, self.loader.hmi_times)
        hmix, hmiy, hmi_data = self.alignment._load_hmi_axes(self.loader.hmi_files, best_id)
        relevant_hmix, relevant_hmiy, relevant_hmi_data = self.alignment.identify_relevant_hmi_data(coords_new, hmix, hmiy, hmi_data)

        synthetic_original, synthetic_final = None, None

        if use_syntheic_hmi_viz:
            synthetic_original, orig_indicies = self.alignment.build_synthetic_hmi_on_coords(original_coords, delta = 20)
            self.cfg.log(f"Built syntheic HMI for original coordinates using {len(np.unique(orig_indicies))} unique HMI frames")
            synthetic_final, final_indicies = self.alignment.build_synthetic_hmi_on_coords(final_coords, delta = 20)
            self.cfg.log(f"Built syntheic HMI for final coordinates using {len(np.unique(final_indicies))} unique HMI frames")
            print("set synthetic variables")
        else:
            interpolator = self.alignment.construct_interpolator(relevant_hmix, relevant_hmiy, relevant_hmi_data)
            synthetic_original = self.alignment.interpolate_hmi_to_coords(interpolator, original_coords)
            synthetic_final = self.alignment.interpolate_hmi_to_coords(interpolator, final_coords)
            print("set synthetic variables")
            self.cfg.log("Using legacy single-frame HMI visualization mode")

        # print("Synthetic original:", synthetic_original)
        # print("Synthetic final:", synthetic_final)
        return (relevant_hmix, relevant_hmiy, relevant_hmi_data), synthetic_original, synthetic_final

    def plot_results(
                self,
                original_coords,
                final_coords,
                best_params,
                save_path: str,
                slit_fitted_params = None,
                slit_fitted_losses = None,
                use_synthetic_hmi_viz = True,
                show = True
        ):
           
            """
            Generates and saves two separate diagnostic figures per raster repeat:
            1. A 2x2 grid of spatial comparisons and difference maps.
            2. A 2x1 panel showing parameter trajectories and loss evolution.
    
            Parameters:
            -----------
            original_coords (numpy.ndarray): Unaligned DKIST spatial coordinates.
            final_coords (numpy.ndarray): Final aligned DKIST spatial coordinates.
            best_params (tuple): Best optimization parameters found.
            save_path (str): Base file path used for saving the output figures.
            slit_fitted_params (numpy.ndarray, optional): Array of parameters fitted per slit.
            slit_fitted_losses (numpy.ndarray, optional): Array of loss values recorded per slit.
            use_synthetic_hmi_viz (bool, optional): If True, uses multi-frame time-matched synthetic HMI background.
            show (bool, optional): If True, displays the figures via plt.show(). Default is True.
            """
           
            hmi_data, synthetic_original, synthetic_final = self._prepare_visualization_data(original_coords, final_coords, best_params, use_synthetic_hmi_viz)  
            relevant_hmix, relevant_hmiy, relevant_hmi_data = hmi_data
    
            repeat_ranges = getattr(self.loader, "repeat_ranges", [(0, final_coords.shape[0])]) #gets raster-repeat boundaries from "repeat ranges" attribute if it exists, otherwise assume a single raster repeat. Is a list of tuples
            repeat_count = len(repeat_ranges)
            base_path = Path(save_path)
    
            for repeat_number, (repeat_start, repeat_end) in enumerate(repeat_ranges, start = 1):
                rep_orig_coords = original_coords[repeat_start:repeat_end]
                rep_final_coords = final_coords[repeat_start:repeat_end]
                rep_intensities = self.loader.intensities[repeat_start:repeat_end]
                rep_synth_orig = synthetic_original[repeat_start:repeat_end]
                rep_synth_final = synthetic_final[repeat_start:repeat_end]
    
                rep_slit_params = None
                if slit_fitted_params is not None:
                    rep_slit_params = slit_fitted_params[repeat_start:repeat_end]
    
                rep_slit_losses = None
                if slit_fitted_losses is not None:
                    rep_slit_losses = slit_fitted_losses[repeat_start:repeat_end]
    
                if rep_orig_coords.shape[0] != rep_intensities.shape[0] or rep_final_coords.shape[0] != rep_intensities.shape[0]:
                    self.cfg.log(
                        f"Skipping repeat {repeat_number}/{repeat_count} plot due to shape mismatch: "
                        f"original={rep_orig_coords.shape}, final={rep_final_coords.shape}, intensities={rep_intensities.shape}"
                    )
                    continue
    
                suffix_tag = f"_repeat_{repeat_number}" if repeat_count > 1 else "" # Suffix/prefix handling for multi-repeat vs single-repeat datasets
    
                #FIGURE 1: 2x2 Alignment Comparison and Difference Maps
    
                fig_maps, axes_maps = plt.subplots(2, 2, figsize=[12,10])
    
                # Panel 1: Original DKIST over background HMI
                ax = axes_maps[0, 0]
                ax.set_title(f"DKIST data over middle HMI \n(repeat {repeat_number})")
                ax.imshow(relevant_hmi_data, extent=[relevant_hmix[0], relevant_hmix[-1], relevant_hmiy[0], relevant_hmiy[-1]], cmap="grey", origin="lower")
                mesh = ax.pcolormesh(rep_orig_coords[:, :, 0], rep_orig_coords[:, :, 1], rep_intensities, cmap="plasma", alpha=0.8, shading="auto")
                fig_maps.colorbar(mesh, ax=ax)
    
                # Panel 2: Difference before alignment
                ax = axes_maps[0, 1]
                ax.set_title(
                    f"Diff: DKIST and synthetic HMI \n(repeat {repeat_number})"
                    if use_synthetic_hmi_viz
                    else f"Diff: DKIST and HMI \n(repeat {repeat_number})"
                )
                ax.imshow(relevant_hmi_data, extent=[relevant_hmix[0], relevant_hmix[-1], relevant_hmiy[0], relevant_hmiy[-1]], cmap="grey", origin="lower")
                mesh = ax.pcolormesh(rep_orig_coords[:, :, 0], rep_orig_coords[:, :, 1], rep_intensities - rep_synth_orig, cmap="bwr", alpha=1, vmin=-0.5, vmax=0.5, shading="auto")
                fig_maps.colorbar(mesh, ax=ax)
    
                # Panel 3: Final aligned DKIST over HMI
                ax = axes_maps[1, 0]
                ax.set_title(
                    f"DKIST slit-by-slit aligned over synthetic HMI \n(repeat {repeat_number})"
                    if use_synthetic_hmi_viz
                    else f"DKIST slit-by-slit aligned \n(repeat {repeat_number})"
                )
                ax.imshow(relevant_hmi_data, extent=[relevant_hmix[0], relevant_hmix[-1], relevant_hmiy[0], relevant_hmiy[-1]], cmap="grey", origin="lower")
                mesh = ax.pcolormesh(rep_final_coords[:, :, 0], rep_final_coords[:, :, 1], rep_intensities, cmap="plasma", alpha=1, shading="auto")
                fig_maps.colorbar(mesh, ax=ax)
    
                # Panel 4: Difference after alignment
                ax = axes_maps[1, 1]
                ax.set_title(
                    f"Diff: DKIST after slit-by-slit and synthetic HMI \n(repeat {repeat_number})"
                    if use_synthetic_hmi_viz
                    else f"Diff: DKIST after slit-by-slit and HMI \n(repeat {repeat_number})"
                )
                ax.imshow(relevant_hmi_data, extent=[relevant_hmix[0], relevant_hmix[-1], relevant_hmiy[0], relevant_hmiy[-1]], cmap="grey", origin="lower")
                mesh = ax.pcolormesh(rep_final_coords[:, :, 0], rep_final_coords[:, :, 1], rep_intensities - rep_synth_final, cmap="bwr", alpha=1, vmin=-0.5, vmax=0.5, shading="auto")
                fig_maps.colorbar(mesh, ax=ax)
    
                fig_maps.tight_layout()
                maps_save_path = base_path.with_name(f"{base_path.stem}_maps{suffix_tag}{base_path.suffix}")
                fig_maps.savefig(maps_save_path, dpi=300, bbox_inches="tight")
                self.cfg.log(f"Spatial maps plot saved to {maps_save_path}")
    
                #FIGURE 2: Parameter and Loss Evolution
    
                #Panel 5: Parameter evolution across slits
                fig_diag, (ax_params, ax_loss) = plt.subplots(2, 1, figsize=[10, 8])
    
                if rep_slit_params is not None:
                    slit_indices = np.arange(rep_slit_params.shape[0])
                    param_names = [
                        "CRVAL1 shift", "CRVAL3 shift",
                        "PC1_1 shift", "PC3_1 shift",
                        "PC1_3 shift", "PC3_3 shift",
                    ]
                    for p_id, p_name in enumerate(param_names):
                        ax_params.plot(slit_indices, rep_slit_params[:, p_id], label=p_name)
    
                    ax_params.set_title(f"Slit-by-slit parameter evolution across raster repeat {repeat_number})")
                    ax_params.set_xlabel("Slit Index")
                    ax_params.set_ylabel("Parameter Value")
                    ax_params.legend(loc = "best", fontsize = 8, ncol = 2)
                    ax_params.grid(True, alpha = 0.3)
                else:
                    ax_params.set_title(f"Evolution of fitted slit-by-slit parameters across raster repeat {repeat_number}")
                    ax_params.text(0.5, 0.5, "No slit-by-slit fitted parameters available", ha="center", va="center")
                    ax_params.set_axis_off()
    
                #Panel 6: Loss evolution across slits
                if rep_slit_losses is not None:
                    loss_indices = np.arange(rep_slit_losses.shape[0])
                    ax_loss.plot(loss_indices, rep_slit_losses, label="Loss", color="red", marker = ".")
                    ax_loss.set_title(f"Slit-by-slit loss evolution across raster repeat {repeat_number})")
                    ax_loss.set_xlabel("Slit Index")
                    ax_loss.set_ylabel("Loss (Negative Correlation)")
                    ax_loss.legend(loc = "best", fontsize = 8, ncol = 2)
                    ax_loss.grid(True, alpha = 0.3)
                else:
                    ax_loss.set_title(f"Evolution of fitted slit-by-slit losses across raster repeat {repeat_number}")
                    ax_loss.text(0.5, 0.5, "No slit-by-slit fitted losses available", ha="center", va="center")
                    ax_loss.set_axis_off()
    
                fig_diag.tight_layout()
                diag_save_path = base_path.with_name(f"{base_path.stem}_diagnostics{suffix_tag}{base_path.suffix}")
                fig_diag.savefig(diag_save_path, dpi=300, bbox_inches="tight")
                self.cfg.log(f"Parameter and loss evolution plot saved to {diag_save_path}")
                
            if show:
                plt.show()


if __name__ == "__main__":

    run = True
    use_synthetic_hmi_viz = True
 
    # path_to_dkist_data = "/Users/jamescrowley/Documents/summer_2026/research/pid_3_35/XVNDZY"
    # path_to_sunpy = "~/sunpy/data/"

    # path_to_dkist_data = "C:\\Projects\\Dkist_data\\KRBVTD"
    # path_to_sunpy = "C:\\Projects\\HMI_data"

    path_to_dkist_data = "C:\\Vighnesh Personal\\DKIST Alignment Data\\pid_3_35\\XVNDZY"
    path_to_sunpy = "C:\\Vighnesh Personal\\DKIST Alignment Data\\HMI Data"
    
    output_folder = "saved_plots"
    filename = "my_plot.png"

    os.makedirs(output_folder, exist_ok=True)
    save_path = os.path.join(output_folder, filename)
    
    cfg = Config(
    path_to_dkist_data=path_to_dkist_data, 
    path_to_sunpy=path_to_sunpy, 
    # wavelength_index=30, 
    raster_repeats=0,
    verbose=True,
    grid_search=True # Try setting this option to True if your dataset is QS or doens't have a clear feature, like a sunspot. 
    )
    cfg.log("Run =", run)

    # 1 Load Data
    cfg.log("LOADING DATA")
    loader = DataLoader(cfg)
    cfg.log(f"Requested raster repeats: {cfg.raster_repeats}")

    # 1 Setup coords and Alignment
    cfg.log("ALIGNING")
    alignment = Alignment(cfg, loader)
    original_dkist_coords = alignment.construct_dkist_coords(loader.fixed_keywords, loader.changing_keywords, [0, 3, 0, 0, 0, 0])

    slit_fitted_params = None
    slit_fitted_losses = None

    if run:
        initial_guess = [-1.54496818e+00, 1.24362323e+01, -4.59627643e-03, -6.24326444e-03, 2.50216084e-02, -3.68731789e-03]
        # initial_guess = [0,0,0,0,0,0]
        bounds = [(-20, 20), (-20, 20), (-1, 1), (-1, 1), (-1, 1), (-1, 1)]
        save_slit_fit_parameters_path = os.path.join(output_folder, "slit_fit_parameters.npy")

        best_parameters, success, final_coordinates, slit_fitted_parameters, slit_fitted_losses = alignment.alignment_main(
            initial_guess,
            bounds,
            return_slit_fitted_parameters=True,
            save_slit_fitted_parameters_path=save_slit_fit_parameters_path,
        )

        cfg.log('Optimization converged:', success)
        cfg.log('Best parameters from rough alignment:', best_parameters)

    else:
        best_parameters = [-1.54496818e+00, 1.24362323e+01, -4.59627643e-03, -6.24326444e-03, 2.50216084e-02, -3.68731789e-03]


    # 3 Generate Plots
    plotter = Plot(cfg, loader, alignment)
    plotter.plot_results(
        original_coords=original_dkist_coords,
        final_coords=final_coordinates,
        best_params=best_parameters,
        save_path=save_path,
        slit_fitted_params=slit_fitted_parameters,
        slit_fitted_losses=slit_fitted_losses,
        use_synthetic_hmi_viz=use_synthetic_hmi_viz,
        show=True,
    )

    cfg.log("DONE")