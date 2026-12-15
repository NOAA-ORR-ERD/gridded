#!/usr/binenv python

import logging
import warnings
from datetime import datetime, timedelta
from textwrap import dedent

import netCDF4 as nc4
import numpy as np

from gridded.utilities import (
    parse_filename_dataset_args,
    search_netcdf_vars,
)


class OutOfTimeRangeError(ValueError):
    """
    Used for when data is asked for outside of the range of times supported by a Time object.
    """


class TimeSeriesError(ValueError):
    """
    Used for when data is asked for outside of the range of times supported by a Time object.
    """


def offset_as_iso_string(offset_hours):
    """
    returns the offset as an isostring:

    -8:00

    3:30

    etc ...
    """
    if offset_hours is None:
        return ""
    else:
        sign = "-" if offset_hours < 0 else "+"
        hours = int(abs(offset_hours))
        minutes = int((abs(offset_hours) - hours) * 60)
        return f"{sign}{hours:0>2}:{minutes:0>2}"


def parse_time_offset(unit_str):
    # NOTE: this uses dateutil -- which isn't otherwise required
    #       we could write it by hand instead.
    """
    Find the time offset from a CF-style time units string.

    Follows the ISO format(s):

    ('UTC', 'days since 2024-1-1T00:00:00Z'), ('UTC-0', 'days since
    2024-1-1T00:00:00+00:00'), ('naive', 'days since 2024-1-1T00:00:00'),
    ('offset-7', 'days since 2024-1-1T00:00:00-7:00')
    :param unit_str: CF-style time unit string
    :returns: Number: hours, str: name:

    """
    import dateutil

    t_string = unit_str.split("since")[1]
    try:
        dt = dateutil.parser.parse(t_string)
    except dateutil.parser.ParserError:
        logging.warning(f"Couldn't parse TZ offset in time string: '{t_string}'. Setting to default")
        offset = None
    else:
        offset = dt.utcoffset()
    if offset is None:
        offset_hours = None
        name = None
    else:
        offset_hours = offset.total_seconds() / 3600
        name = dt.tzname()
        if name is None:
            name = offset_as_iso_string(offset_hours)
    return offset_hours, name


class Time:
    _instance_count = 0
    default_names = {"data": ["time", "ocean_time", "t", "wind_time"]}
    cf_names = {"data": ["time", "ocean_time", "wind_time"]}

    def __init__(
        self,
        data=None,
        filename=None,
        varname=None,
        tz_offset=None,
        new_tz_offset=None,
        tz_offset_name="",
        origin=None,
        displacement=None,
        name=None,
        *args,
        **kwargs,
    ):
        """
        Representation of a time axis.

        Provides interpolation alphas and indexing.
                :param data: Ascending list of times to use
                :type data: Sequence of `datetime.datetime` objects.

                :param filename=None: name of file data was loaded from -- informational only
                :param varname=None: name of variable in data file -- informational only

                :param tz_offset=None: Timezone offset of the data. If not provided it will be NOne ("Naive")
                                       e.g. offset is not known. Use zero for UTC.
                :type tz_offset: float or integer hours

                :param new_tz_offset: Timezone offset desired -- from the offset specified by tz_offset.
                :type new_tz_offset: float or integer hours

                :param tz_offset_name="": name for the time zone offset, if desired.
                                          example: "Pacific Daylight Time"
                                          NOTE: only informational -- it's up to
                                          you to have the tz_offset correct.
                :type tz_offset_name: str.

                :param origin: shifts the time interval to begin at the time specified
                :type origin: `datetime.datetime`

                :param displacement: displacement to apply to the time data.
                       Allows shifting entire time interval into future or past
                :type displacement: `datetime.timedelta`

        """
        self.name = name
        if isinstance(data, Time):
            self.data = data.data
        elif data is None:
            self.data = np.array([datetime.now().replace(second=0, microsecond=0)])
        else:
            self.data = np.asarray(data)

        # Quick check to ensure data is 'datetime-like' enough
        try:
            self.data += timedelta(seconds=0)
        except TypeError:
            raise TypeError(f"Time datatype: {self.data.dtype} not compatible with datetime.")

        if origin is not None:
            diff = self.data[0] - origin
            self.data -= diff

        self.filename = filename
        self.varname = varname
        self.tz_offset_name = tz_offset_name

        # set the private attribute directly, because using the property
        #  can cause the data to be shifted twice in case of loading from a
        #  serialization of this object
        self._tz_offset = tz_offset

        if new_tz_offset is not None:
            if self._tz_offset is None:
                raise ValueError(
                    "You cannot specify a new_tz_offset without specifying the current offset"
                    "i.e. tz_offset can not be None. Use 0 for UTC."
                )
            # this will shift it relative to tz_offset
            self.tz_offset = new_tz_offset

        if displacement is not None:
            self.displacement = displacement

        if not self._timeseries_is_ascending(self.data):
            raise TimeSeriesError("Time sequence is not ascending")
        if self._has_duplicates(self.data):
            raise TimeSeriesError("Time sequence has duplicate entries")
        super().__init__(*args, **kwargs)

    @staticmethod
    def locate_time_var_from_var(datavar):
        if hasattr(datavar, "time") and datavar.time in datavar._grp.dimensions.keys():
            varname = datavar.time
        else:
            varname = datavar.dimensions[0] if "time" in datavar.dimensions[0] else None

        return varname

    @classmethod
    def from_netCDF(
        cls,
        filename=None,
        dataset=None,
        varname=None,
        datavar=None,
        tz_offset=None,
        new_tz_offset=None,
        tz_offset_name=None,
        origin=None,
        displacement=None,
        name=None,
        **kwargs,
    ):
        """
        Construct a Time object from a netcdf file.

        By default, this will attempt to discover the data variable to use.
        If the file is not standards conforming, you can specify the time
        variable name, or another variable, for which you want the corresponding
        times.

        :param filename=None: name of netcdf file

        :param dataset=None: netcdf dataset object (only one of filename or
                             dataset should be specified)

        :param varname=None: Name of the time variable.

        :param datavar=None: A netcdf variable or name of netcdf variable
                             for which you want the corresponding time
                             object.

                             It will try to find the time variable that
                             corresponds to the passed in variable.

        :param tz_offset=None: Timezone offset from UTC the data are in, in hours.
                               If None: offset will be read from file, if present.
                               If no offset is specified in the file, UTC (tz_offset=0)
                               will be assumed.
                               If 'Naive', then no offset will be assigned.
        :type tz_offset: Number in hours.

        :param new_tz_offset=None: New Timezone offset from UTC desired in hours.
                                   Data will be shifted to the new offset.
                                   If tz_offset is set to Naive, then this will fail.
                                   (It can't be changed without knowing what it was to begin with)
        :type new_tz_offset: Number in hours.

        :param tz_offset_name="": name for the time zone offset, if desired.
                                  example: "Pacific Daylight Time"
                                  NOTE: only informational -- it's up to
                                  you to have the tz_offset correct.
        :type tz_offset_name: str.

        """
        ds, dg = parse_filename_dataset_args(filename=filename, dataset=dataset)
        if name is None:
            name = cls.__name__ + "_" + str(cls._instance_count)
            cls._instance_count += 1
        if varname is None:
            nc_vars = search_netcdf_vars(cls, ds, dg)
            tvar = nc_vars[list(cls.default_names.keys())[0]]
            if tvar is None:
                warnings.warn(
                    "No time variables found in the dataset. "
                    "Returning a constant time object, but in future will raise an error."
                )
                return (
                    cls.constant_time()
                )  # this is necessary until the refactor where variable.time = None is supported
                # raise ValueError("No time variables found in the dataset.")
            varname = tvar.name
            if datavar is not None:
                if isinstance(datavar, str):
                    datavar = ds.variables[datavar]
                if datavar.dimensions[0] != tvar.dimensions[0]:
                    raise ValueError(
                        f"Time variable '{varname}' does not match the first dimension of "
                        f"the data variable '{datavar.name}'."
                    )
        elif isinstance(varname, str):
            tvar = ds.variables[varname]

        # figure out the timezone_offset
        if isinstance(tz_offset, str) and tz_offset.lower() == "naive":
            tz_offset = None
            name = "No Timezone Specified"
        elif tz_offset is None:
            # look in the time units attribute:
            tz_offset, name = parse_time_offset(tvar.units)
            # assuming, for netcdf files, that no specified offset is UTC (CF standard)
            if tz_offset is None:
                tz_offset = 0
                name = "UTC"
        else:
            name = offset_as_iso_string(tz_offset)
        if tz_offset_name is None:
            tz_offset_name = name

        tdata = nc4.num2date(tvar[:], units=tvar.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        # Fixme: use the name and pass it through?
        time = cls(
            data=tdata,
            filename=filename,
            varname=varname,
            tz_offset=tz_offset,
            new_tz_offset=new_tz_offset,
            tz_offset_name=tz_offset_name,
            origin=origin,
            displacement=displacement,
            name=name,
            **kwargs,
        )
        return time

    @classmethod
    def constant_time(cls):
        """
        Returns a Time object that represents a single point in time.

        In practice, that's a Time object with a single datetime

        """
        return cls(data=np.array([datetime.now()]))

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, data):
        # If it's passed in a Time object, it gets its data object
        # Fixme: Why? this seems like more magic than necessary
        if isinstance(data, self.__class__) or data.__class__ in self.__class__.__mro__:
            data = data.data
        # add check for valid datetime list?
        self._data = np.asarray(data)

    @property
    def info(self):
        """
        Provides info about this Time object.
        """
        msg = f"""
              Time object:
                filename: {self.filename}
                varname: {self.varname}
                first timestep: {self.min_time}
                final timestep: {self.max_time}
                number of timesteps: {len(self.data)}
              """

        return dedent(msg)

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

    def _diff(self, other, fail_early=False):
        diff = {}
        if not isinstance(other, self.__class__):
            diff["class"] = (self.__class__, other.__class__)
            return diff

        if len(other.data) == 1 and len(self.data) == 1:
            # if both are constant time, then we don't care about the values
            pass
        else:
            if not np.array_equal(self.data, other.data):
                # if the lengths are 1, then we don't care about the values, because they are constant time
                diff["data"] = (self.data, other.data)
                if fail_early:
                    return diff
        if self.tz_offset != other.tz_offset:
            diff["tz_offset"] = (self.tz_offset, other.tz_offset)
            if fail_early:
                return diff

        return diff if diff else None

    def __eq__(self, other):
        return self._diff(other, fail_early=True) is None

    def __ne__(self, other):
        return not self.__eq__(other)

    def _timeseries_is_ascending(self, ts):
        return np.all(np.sort(ts) == ts)

    def _has_duplicates(self, time):
        return len(np.unique(time)) != len(time) and len(time) != 1

    @property
    def min_time(self):
        """
        First time in series.

        :rtype: datetime.datetime

        """
        return self.data[0]

    @property
    def max_time(self):
        """
        Last time in series.

        :rtype: datetime.datetime

        """
        return self.data[-1]

    @property
    def tz_offset(self):
        """
        Timezone offset of the time series.

        :rtype: number

        """
        return self._tz_offset

    @tz_offset.setter
    def tz_offset(self, offset):
        """
        Set the timezone offset of the time series.

        Replaces the current offset by reverting the current offset and applying
        the new offset.

        :param offset: offset to adjust for timezone, in hours.
        :type offset: float, integer hours

        """
        if self._tz_offset is not None and offset is not None:
            # undo previous offset
            self.data -= timedelta(hours=self._tz_offset)
            # set new offset
            self.data += timedelta(hours=offset)

        self._tz_offset = offset

    @property
    def displacement(self):
        if not hasattr(self, "_displacement"):
            self._displacement = None
        return self._displacement

    @displacement.setter
    def displacement(self, displacement):
        if not hasattr(self, "_displacement") or self._displacement is None:
            if displacement is None:
                self._displacement = None
                return
            if isinstance(displacement, (float, int)):
                displacement = timedelta(hours=displacement)
            self.data += displacement
            self._displacement = displacement
        else:
            # why not jsut make  this an init thing, then??
            raise AttributeError("displacement is settable only once")

    def get_time_array(self):
        """
        Returns a copy of the internal data array.
        """
        return self.data.copy()

    def time_in_bounds(self, time):
        """
        Checks if time provided is within the bounds represented by this object.

        :param time: time to be queried
        :type time:`datetime.datetime`
        :rtype: bool

        """
        return not ((time < self.min_time) or (time > self.max_time))

    def valid_time(self, time):
        """
        Raises a OutOfTimeRangeError if time is not within the bounds of the timeseries.

        :param time: a datetime object that you want to check.

        """
        # if time < self.min_time or time > self.max_time:
        if not self.time_in_bounds(time):
            raise OutOfTimeRangeError(
                f"time specified: ({time.isoformat()}) is not within the bounds of "
                f"({self.min_time.isoformat()} to {self.max_time.isoformat()})"
            )

    def index_of(self, time, extrapolate=False):
        """
        Returns the index of the provided time with respect to the time intervals in the file.

        :param time: Time to be queried
        :type time:`datetime.datetime`
        :param extrapolate: whether to allow extrapolation: i.e. will not raise
            if outside the bounds of the time data.
        :type extrapolate: bool

        :return: index of first time before specified time, or len(self.data) if time is after the last time in the series.
        :rtype: integer

        """
        if not (extrapolate or len(self.data) == 1):
            self.valid_time(time)
        index = np.searchsorted(self.data, time)
        if len(self.data) == 1:
            index = 0
        return index

    def interp_alpha(self, time, extrapolate=False):
        """
        Returns interpolation alpha for the specified time.

        This is the weighting to give the index before
        -- 1-alpha would be the weight to the index after.


        :param time: Time to be queried
        :type time: `datetime.datetime`

        :param extrapolate: if True, 0.0 (before) or 1.0 (after) is returned.
                            if False, a ValueError is raised if outside the time series.
        :type extrapolate: bool

        :return: interpolation alpha
        :rtype: float (0 <= r <= 1)

        """
        if (not extrapolate) and (not len(self.data) == 1):
            self.valid_time(time)
        i0 = self.index_of(time, extrapolate)
        if i0 > len(self.data) - 1:
            return 1.0
        if i0 == 0:
            return 0.0
        t0 = self.data[i0 - 1]
        t1 = self.data[i0]
        return (time - t0).total_seconds() / (t1 - t0).total_seconds()

    def interpolation_alpha(self, time, extrapolate=False):
        """
        Returns interpolation alpha for the specified time

        This is the weighting to give the index before
        -- 1-alpha would be the weight to the index after.


        :param time: Time to be queried
        :type time: `datetime.datetime`

        :param extrapolate: if True, 0.0 (before) or 1.0 (after) is returned.
                            if False, a ValueError is raised if outside the time series.
        :type extrapolate: bool

        :return: interpolation alpha
        :rtype: float (0 <= r <= 1)
        """
        return self.index_of(time, extrapolate), self.interp_alpha(time, extrapolate)
