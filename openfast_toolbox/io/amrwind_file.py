"""Read AMR-Wind NETCDF file

"""
import os
import xarray as xr
import numpy as np

class AMRWindFile(dict):
    """ 
    Read a AMR-Wind output file (.nc)
    """

    @staticmethod
    def defaultExtensions():
        """ List of file extensions expected for this fileformat"""
        return ['.nc']

    @staticmethod
    def formatName():
        """ Short string (~100 char) identifying the file format"""
        return 'NetCDF plane sampling file from AMRWind'

    @staticmethod
    def priority(): return 60 # Priority in weio.read fileformat list between 0=high and 100:low

    def __init__(self, filename=None, timestep=None, output_frequency=None, **kwargs):
        self.filename   = filename
        self.amrwind_dt = timestep
        self.output_dt  = timestep * output_frequency if timestep else None
            
        if filename:
            self.read(**kwargs)

    def read(self, filename=None, group_name=None):
        """
        Parameters
        ----------
        
        group_name : str,
            group name inside netcdf file that you want to read, e.g. p_slice

        TODO: see if group_name can be avoided, and add a read_group function
        """   
        # --- Standard tests and exceptions (generic code)
        if filename:
            self.filename = filename
        if not self.filename:
            raise Exception('No filename provided')
        if not os.path.isfile(self.filename):
            raise OSError(2,'File not found:',self.filename)
        if os.stat(self.filename).st_size == 0:
            raise Exception('File is empty:',self.filename)
        
        
        ds = xr.open_dataset(self.filename,group=group_name)
        if self.output_dt is None:
            time = xr.open_dataset(self.filename)['time'].values
            self.output_dt = float(time[1] - time[0])

        xyz = ds['coordinates'].values
        axes, idx = zip(*(np.unique(xyz[:, i], return_inverse=True) for i in range(3)))
        self.nt = ds.sizes['num_time_steps']
        self.nx, self.ny, self.nz = map(len, axes)
        if self.nx * self.ny * self.nz != len(xyz):
            raise ValueError('Sampling points are not on an axis-aligned grid')

        c = {"t": ("t", np.arange(self.nt) * self.output_dt,
                   {"description": "time from start of simulation", "units": "s"})}
        v = {}
        for k, u, desc, a in zip("xyz", "uvw", ("axial", "lateral", "vertical"), axes):
            c[k] = (k, a, {"description": "{0} coordinate".format(desc), "units": "m"})
            vel = np.full((self.nt, self.nx, self.ny, self.nz), np.nan)
            vel[:, idx[0], idx[1], idx[2]] = ds["velocity" + k].values
            v[u] = (("t", "x", "y", "z"), vel, {"description": "velocity along {0}".format(k), "units": "m/s"})

        self.data = xr.Dataset(v, coords=c, attrs={"original file": self.filename})


    def write(self, filename=None):
        """ Rewrite object to file, or write object to `filename` if provided """
        if filename:
            self.filename = filename
        if not self.filename:
            raise Exception('No filename provided')
        raise NotImplementedError()

    def toDataFrame(self):
        """ Returns object into one DataFrame, or a dictionary of DataFrames"""
        # --- Example (returning one DataFrame):
        #  return pd.DataFrame(data=np.zeros((10,2)),columns=['Col1','Col2'])
        # --- Example (returning dict of DataFrames):
        #dfs={}
        #cols=['Alpha_[deg]','Cl_[-]','Cd_[-]','Cm_[-]']
        #dfs['Polar1'] = pd.DataFrame(data=..., columns=cols)
        #dfs['Polar1'] = pd.DataFrame(data=..., columns=cols)
        # return dfs
        raise NotImplementedError()

    # --- Optional functions
    def __repr__(self):
        """ String that is written to screen when the user calls `print()` on the object. 
        Provide short and relevant information to save time for the user. 
        """
        s='<{} object>:\n'.format(type(self).__name__)
        s+='|Main attributes:\n'
        s+='| - filename: {}\n'.format(self.filename)
        # --- Example printing some relevant information for user
        #s+='|Main keys:\n'
        #s+='| - ID: {}\n'.format(self['ID'])
        #s+='| - data : shape {}\n'.format(self['data'].shape)
        s+='|Main methods:\n'
        s+='| - read, write, toDataFrame, keys'
        return s

