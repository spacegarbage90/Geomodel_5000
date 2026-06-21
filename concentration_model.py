"""
3D ordinary kriging of soil/groundwater concentration data
onto a regular grid, with log-transform, anisotropy.
"""

import numpy as np
import pandas as pd
from pykrige.ok3d import OrdinaryKriging3D
import matplotlib.pyplot as plt
from scipy.stats import lognorm, norm


class ConcentrationModel:

    def __init__(self, name='Contaminant', units='mg/kg',
                 guideline=None, log_transform=True, zero_offset=1e-6):
        self.name          = name
        self.units         = units
        self.guideline     = guideline
        self.log_transform = log_transform
        self.zero_offset   = zero_offset

        # Data
        self._x   = None
        self._y   = None
        self._z   = None
        self._c   = None   # raw concentrations
        self._c_t = None   # transformed concentrations (log or raw)

        # Variogram
        self.variogram_model  = None
        self.variogram_params = {}
        self._ok3d            = None

        # Results
        self._conc_kriged = None   # 1D, on grid points
        self._conc_var    = None   # 1D kriging variance
        self._grid_xyz    = None   # (N, 3) grid points used for kriging

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_data(self, source, x_col='X', y_col='Y', z_col='Z', c_col='concentration'):
        """
        Load concentration data from a CSV file or a pandas DataFrame.

        Parameters
        ----------
        source : str or pd.DataFrame
            Path to CSV or a DataFrame with columns for X, Y, Z, concentration.
        x_col, y_col, z_col, c_col : str
            Column names for coordinates and concentration.
        """
        if isinstance(source, str):
            df = pd.read_csv(source)
        elif isinstance(source, pd.DataFrame):
            df = source.copy()
        else:
            raise TypeError("source must be a file path string or a pandas DataFrame")

        for col in [x_col, y_col, z_col, c_col]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found. Available: {list(df.columns)}")

        # Drop rows with missing concentration
        df = df.dropna(subset=[c_col])

        self._x = df[x_col].values.astype(float)
        self._y = df[y_col].values.astype(float)
        self._z = df[z_col].values.astype(float)
        self._c = df[c_col].values.astype(float)

        # Apply log transform if requested
        if self.log_transform:
            self._c_t = np.log(self._c + self.zero_offset)
        else:
            self._c_t = self._c.copy()

        print(f"Loaded {len(self._c)} data points.")
        print(f"  Concentration range: {self._c.min():.4g} – {self._c.max():.4g} {self.units}")
        print(f"  Z range: {self._z.min():.1f} – {self._z.max():.1f} m")
        if self.log_transform:
            print(f"  Log-transformed for kriging.")

    def load_data_arrays(self, x, y, z, c):
        """
        Load concentration data directly from numpy arrays.

        Parameters
        ----------
        x, y, z : array-like
            Coordinate arrays (metres).
        c : array-like
            Concentration values.
        """
        df = pd.DataFrame({'X': x, 'Y': y, 'Z': z, 'concentration': c})
        self.load_data(df)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def summary(self):
        """Print summary statistics of the loaded concentration data."""
        self._check_data()
        c = self._c
        print(f"\n--- {self.name} Concentration Summary ---")
        print(f"  N points  : {len(c)}")
        print(f"  Min       : {c.min():.4g} {self.units}")
        print(f"  Max       : {c.max():.4g} {self.units}")
        print(f"  Mean      : {c.mean():.4g} {self.units}")
        print(f"  Median    : {np.median(c):.4g} {self.units}")
        print(f"  Std dev   : {c.std():.4g} {self.units}")
        if self.guideline is not None:
            n_exceed = np.sum(c > self.guideline)
            print(f"  > guideline ({self.guideline} {self.units}): {n_exceed} / {len(c)} points")

    def plot_histogram(self):
        """Plot histogram of raw and log-transformed concentrations."""
        self._check_data()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].hist(self._c, bins=20, color='#4A9B8E', edgecolor='k', alpha=0.8)
        axes[0].set_xlabel(f'Concentration ({self.units})')
        axes[0].set_ylabel('Count')
        axes[0].set_title(f'{self.name} — Raw')
        if self.guideline is not None:
            axes[0].axvline(self.guideline, color='red', linestyle='--',
                            linewidth=1.5, label=f'Guideline ({self.guideline})')
            axes[0].legend()

        axes[1].hist(np.log(self._c + self.zero_offset), bins=20,
                     color='#7B2D2D', edgecolor='k', alpha=0.8)
        axes[1].set_xlabel(f'log(Concentration + {self.zero_offset})')
        axes[1].set_ylabel('Count')
        axes[1].set_title(f'{self.name} — Log Transformed')

        plt.suptitle(f'{self.name} — Data Distribution', fontweight='bold')
        plt.tight_layout()

    # ------------------------------------------------------------------
    # Variogram fitting
    # ------------------------------------------------------------------

    def fit_variogram(self,
                      variogram_model='exponential',
                      anisotropy_scaling_y=1.0,
                      anisotropy_scaling_z=10.0,
                      anisotropy_angle_x=0.0,
                      anisotropy_angle_y=0.0,
                      anisotropy_angle_z=0.0,
                      variogram_parameters=None,
                      verbose=False):
        """
        Fit the variogram model and build the OrdinaryKriging3D object.

        Parameters
        ----------
        variogram_model : str
            One of 'exponential', 'spherical', 'gaussian', 'linear'.
            Exponential recommended for diffusion-dominated plumes.
            Spherical for advection-dominated with a clear range cutoff.
        anisotropy_scaling_y : float
            Ratio of range in x to range in y. 1.0 = isotropic in horizontal plane.
        anisotropy_scaling_z : float
            Ratio of range in x to range in z. 10.0 means vertical range is
            1/10th the horizontal range — consistent with glacial till K anisotropy.
        anisotropy_angle_x/y/z : float
            Rotation angles (degrees) for anisotropy axes. 0 = aligned with
            coordinate axes.
        variogram_parameters : dict or None
            If provided, override automatic fitting with explicit parameters.
            Keys depend on variogram_model:
              exponential/spherical/gaussian: {'sill': float, 'range': float, 'nugget': float}
              linear: {'slope': float, 'nugget': float}
            Nugget:sill ratio of 0.2-0.4 recommended for soil data to account
            for analytical and sampling uncertainty.
        verbose : bool
            If True, print variogram fitting details.
        """
        self._check_data()

        self.variogram_model  = variogram_model
        self.variogram_params = {
            'anisotropy_scaling_y': anisotropy_scaling_y,
            'anisotropy_scaling_z': anisotropy_scaling_z,
            'anisotropy_angle_x':   anisotropy_angle_x,
            'anisotropy_angle_y':   anisotropy_angle_y,
            'anisotropy_angle_z':   anisotropy_angle_z,
        }

        ok_kwargs = dict(
            variogram_model=variogram_model,
            anisotropy_scaling_y=anisotropy_scaling_y,
            anisotropy_scaling_z=anisotropy_scaling_z,
            anisotropy_angle_x=anisotropy_angle_x,
            anisotropy_angle_y=anisotropy_angle_y,
            anisotropy_angle_z=anisotropy_angle_z,
            verbose=verbose,
            enable_plotting=False,
        )

        if variogram_parameters is not None:
            ok_kwargs['variogram_parameters'] = variogram_parameters
            self.variogram_params['variogram_parameters'] = variogram_parameters

        self._ok3d = OrdinaryKriging3D(
            self._x, self._y, self._z, self._c_t,
            **ok_kwargs
        )

        print(f"Variogram fitted: {variogram_model}")
        print(f"  Anisotropy scaling Z: {anisotropy_scaling_z} "
              f"(vertical range ~1/{anisotropy_scaling_z:.0f} of horizontal)")
        if variogram_parameters:
            print(f"  Manual parameters: {variogram_parameters}")

    def plot_variogram(self):
        """Plot the fitted variogram model against the experimental variogram."""
        if self._ok3d is None:
            raise RuntimeError("Call fit_variogram() before plot_variogram().")

        lags   = self._ok3d.lags
        semivar = self._ok3d.semivariance

        # Evaluate the fitted model
        fitted = self._ok3d.variogram_function(
            self._ok3d.variogram_model_parameters, lags
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(lags, semivar, color='#7B2D2D', s=40, zorder=5,
                   label='Experimental')
        ax.plot(lags, fitted, color='#4A9B8E', linewidth=2,
                label=f'Fitted ({self.variogram_model})')
        ax.set_xlabel('Lag distance (m)')
        ax.set_ylabel('Semivariance')
        ax.set_title(f'{self.name} — Variogram', fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()

    # ------------------------------------------------------------------
    # Kriging
    # ------------------------------------------------------------------

    def krige(self, grid_xyz):
        """
        Execute kriging on the provided grid points.

        Parameters
        ----------
        grid_xyz : np.ndarray, shape (N, 3)
            XYZ coordinates of grid points to evaluate.
            Typically geo_model.grid.regular_grid.values.
        """
        if self._ok3d is None:
            raise RuntimeError("Call fit_variogram() before krige().")

        self._grid_xyz = grid_xyz
        gx = grid_xyz[:, 0]
        gy = grid_xyz[:, 1]
        gz = grid_xyz[:, 2]

        print(f"Kriging {len(gx)} grid points — this may take a moment...")
        self._conc_kriged, self._conc_var = self._ok3d.execute(
            'points', gx, gy, gz
        )

        # Back-transform if log kriging was used
        if self.log_transform:
            self._conc_kriged = np.exp(self._conc_kriged) - self.zero_offset
            self._conc_kriged = np.clip(self._conc_kriged, 0, None)

        print(f"Kriging complete.")
        print(f"  Kriged range: {self._conc_kriged.min():.4g} – "
              f"{self._conc_kriged.max():.4g} {self.units}")
        if self.guideline is not None:
            pct_exceed = np.mean(self._conc_kriged > self.guideline) * 100
            print(f"  Grid points > guideline: {pct_exceed:.1f}%")

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def get_volumes(self, nx, ny, nz):
        """
        Return kriged concentration and variance reshaped to 3D volumes.

        Parameters
        ----------
        nx, ny, nz : int
            Grid dimensions — must match the grid passed to krige().

        Returns
        -------
        conc_3d : np.ndarray, shape (nx, ny, nz)
            Kriged concentration volume.
        var_3d : np.ndarray, shape (nx, ny, nz)
            Kriging variance volume. Take sqrt for standard deviation.
            Note: variance is in log-space if log_transform=True.
        """
        self._check_kriged()
        expected = nx * ny * nz
        if len(self._conc_kriged) != expected:
            raise ValueError(
                f"Grid size mismatch: kriged {len(self._conc_kriged)} points "
                f"but nx*ny*nz = {expected}."
            )
        conc_3d = self._conc_kriged.reshape((nx, ny, nz))
        var_3d  = self._conc_var.reshape((nx, ny, nz))
        return conc_3d, var_3d

    def get_uncertainty_bounds(self, nx, ny, nz, confidence=0.9):
        """
        Return P-low and P-high concentration volumes based on kriging variance.
        Assumes lognormal distribution of uncertainty around the kriged estimate.

        Parameters
        ----------
        nx, ny, nz : int
            Grid dimensions.
        confidence : float
            Confidence interval width. 0.9 = P05/P95, 0.8 = P10/P90.

        Returns
        -------
        c_low : np.ndarray
            Lower bound concentration volume.
        c_high : np.ndarray
            Upper bound concentration volume.
        """
        self._check_kriged()
        alpha    = (1 - confidence) / 2
        z_score  = norm.ppf(1 - alpha)   # standard normal z-score

        conc_3d, var_3d = self.get_volumes(nx, ny, nz)
        std_3d  = np.sqrt(np.abs(var_3d))

        if self.log_transform:
            # Uncertainty in log space, back-transform bounds
            log_mean = np.log(conc_3d + self.zero_offset)
            c_low  = np.exp(log_mean - z_score * std_3d) - self.zero_offset
            c_high = np.exp(log_mean + z_score * std_3d) - self.zero_offset
        else:
            c_low  = conc_3d - z_score * std_3d
            c_high = conc_3d + z_score * std_3d

        c_low  = np.clip(c_low,  0, None)
        c_high = np.clip(c_high, 0, None)

        return c_low, c_high

    def get_exceedance_volume(self, nx, ny, nz):
        """
        Return a boolean volume where kriged concentration exceeds the guideline.
        Requires guideline to be set at instantiation.
        """
        if self.guideline is None:
            raise ValueError("No guideline set. Pass guideline= at instantiation.")
        conc_3d, _ = self.get_volumes(nx, ny, nz)
        return conc_3d > self.guideline

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save(self, filepath):
        """Save the kriged results and metadata to a numpy .npz file."""
        self._check_kriged()
        np.savez(
            filepath,
            conc_kriged=self._conc_kriged,
            conc_var=self._conc_var,
            grid_xyz=self._grid_xyz,
            x=self._x, y=self._y, z=self._z, c=self._c,
            meta=np.array([self.name, self.units,
                           str(self.guideline), str(self.log_transform)])
        )
        print(f"Saved to {filepath}.npz")

    @classmethod
    def load(cls, filepath):
        """Load a previously saved ConcentrationModel from a .npz file."""
        data = np.load(filepath, allow_pickle=True)
        meta = data['meta']
        obj  = cls(
            name=str(meta[0]),
            units=str(meta[1]),
            guideline=float(meta[2]) if meta[2] != 'None' else None,
            log_transform=meta[3] == 'True'
        )
        obj._x            = data['x']
        obj._y            = data['y']
        obj._z            = data['z']
        obj._c            = data['c']
        obj._conc_kriged  = data['conc_kriged']
        obj._conc_var     = data['conc_var']
        obj._grid_xyz     = data['grid_xyz']
        print(f"Loaded ConcentrationModel: {obj.name}")
        return obj

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_data(self):
        if self._c is None:
            raise RuntimeError("No data loaded. Call load_data() or load_data_arrays() first.")

    def _check_kriged(self):
        self._check_data()
        if self._conc_kriged is None:
            raise RuntimeError("No kriging results. Call krige() first.")

    def __repr__(self):
        n  = len(self._c) if self._c is not None else 0
        kr = 'kriged' if self._conc_kriged is not None else 'not kriged'
        return (f"ConcentrationModel(name='{self.name}', units='{self.units}', "
                f"guideline={self.guideline}, n_data={n}, {kr})")


    # ------------------------------------------------------------------
    # Cross section overlay
    # ------------------------------------------------------------------

    def get_section_slice(self, axis, coordinate, nx, ny, nz, extent,
                          plot_resolution=500):
        """
        Interpolate the kriged concentration volume onto a 2D section plane.

        Parameters
        ----------
        axis : str
            'x' for N-S section (fixed x, shows Y vs Z).
            'y' for E-W section (fixed y, shows X vs Z).
        coordinate : float
            World coordinate (metres) of the section plane.
        nx, ny, nz : int
            Grid dimensions.
        extent : list of 6 floats
            [xmin, xmax, ymin, ymax, zmin, zmax].
        plot_resolution : int
            Number of pixels along each axis of the output slice.

        Returns
        -------
        conc_slice : np.ndarray, shape (plot_resolution, plot_resolution)
            Interpolated concentration values on the section plane.
        h_extent : list of 4 floats
            [h_min, h_max, z_min, z_max] for use with imshow extent.
        """
        from scipy.interpolate import RegularGridInterpolator
        self._check_kriged()
        conc_3d, _ = self.get_volumes(nx, ny, nz)

        xmin, xmax, ymin, ymax, zmin, zmax = extent
        x_coords = np.linspace(xmin, xmax, nx)
        y_coords = np.linspace(ymin, ymax, ny)
        z_coords = np.linspace(zmin, zmax, nz)

        interp = RegularGridInterpolator(
            (x_coords, y_coords, z_coords),
            conc_3d,
            method='linear',
            bounds_error=False,
            fill_value=np.nan
        )

        v_coords = np.linspace(zmin, zmax, plot_resolution)

        if axis == 'x':
            idx      = int((coordinate - xmin) / (xmax - xmin) * nx)
            idx      = np.clip(idx, 0, nx - 1)
            x_val    = x_coords[idx]
            h_coords = np.linspace(ymin, ymax, plot_resolution)
            HH, VV   = np.meshgrid(h_coords, v_coords)
            pts      = np.column_stack([
                np.full(HH.size, x_val), HH.ravel(), VV.ravel()
            ])
            h_extent = [ymin, ymax, zmin, zmax]
        else:
            idx      = int((coordinate - ymin) / (ymax - ymin) * ny)
            idx      = np.clip(idx, 0, ny - 1)
            y_val    = y_coords[idx]
            h_coords = np.linspace(xmin, xmax, plot_resolution)
            HH, VV   = np.meshgrid(h_coords, v_coords)
            pts      = np.column_stack([
                HH.ravel(), np.full(HH.size, y_val), VV.ravel()
            ])
            h_extent = [xmin, xmax, zmin, zmax]

        conc_slice = interp(pts).reshape(plot_resolution, plot_resolution)
        return conc_slice, h_extent

    def plot_section_overlay(self, fig, ax, axis, coordinate, nx, ny, nz,
                             extent, plot_resolution=500, threshold=None,
                             cmap='plasma', alpha=0.45, vmax=None,
                             n_contours=5, contour_color='white',
                             contour_linewidth=0.8, contour_fontsize=7):
        """
        Overlay kriged concentration onto an existing lithology cross section.
        Call after GlacialGeoModel.plot_section() which returns fig, ax.

        Parameters
        ----------
        fig, ax : matplotlib Figure and Axes
            Returned by GlacialGeoModel.plot_section().
        axis : str
            'x' or 'y' — must match the section axis used in plot_section().
        coordinate : float
            Section plane coordinate (metres) — must match plot_section().
        nx, ny, nz : int
            Grid dimensions.
        extent : list of 6 floats
            [xmin, xmax, ymin, ymax, zmin, zmax].
        plot_resolution : int
            Pixel resolution — should match plot_section() for alignment.
        threshold : float or None
            Values below this are rendered transparent. If None and guideline
            is set, defaults to 10% of guideline.
        cmap : str
            Matplotlib colormap for concentration.
        alpha : float
            Opacity of the overlay (0=transparent, 1=opaque).
        vmax : float or None
            Maximum concentration for colormap scaling.
        n_contours : int
            Number of contour lines to draw. Set to 0 to disable.
        contour_color : str
            Colour of contour lines.
        contour_linewidth : float
            Width of contour lines.
        contour_fontsize : int
            Font size for contour labels.
        """
        conc_slice, h_extent = self.get_section_slice(
            axis, coordinate, nx, ny, nz, extent, plot_resolution
        )

        # Apply threshold — below threshold renders as transparent (NaN)
        if threshold is None and self.guideline is not None:
            threshold = self.guideline * 0.1
        if threshold is not None:
            conc_slice = np.where(conc_slice >= threshold, conc_slice, np.nan)

        vmax_val = vmax or float(np.nanmax(conc_slice))
        vmin_val = threshold or 0.0

        # Concentration imshow overlay
        im = ax.imshow(
            conc_slice,
            origin='lower',
            aspect='auto',
            extent=h_extent,
            cmap=cmap,
            alpha=alpha,
            vmin=vmin_val,
            vmax=vmax_val,
            interpolation='bilinear'
        )
        plt.colorbar(im, ax=ax, label=f'{self.name} ({self.units})', shrink=0.8)

        # Contour lines
        if n_contours > 0:
            levels = np.linspace(vmin_val, vmax_val, n_contours + 2)[1:-1]
            h_linspace = np.linspace(h_extent[0], h_extent[1], plot_resolution)
            v_linspace = np.linspace(h_extent[2], h_extent[3], plot_resolution)
            cs = ax.contour(
                h_linspace, v_linspace, conc_slice,
                levels=levels,
                colors=contour_color,
                linewidths=contour_linewidth,
                alpha=0.8
            )
            ax.clabel(cs, fmt='%.0f', fontsize=contour_fontsize, inline=True)

        # Guideline contour — distinct red dashed line
        if self.guideline is not None:
            h_linspace = np.linspace(h_extent[0], h_extent[1], plot_resolution)
            v_linspace = np.linspace(h_extent[2], h_extent[3], plot_resolution)
            cs_gl = ax.contour(
                h_linspace, v_linspace, conc_slice,
                levels=[self.guideline],
                colors='red',
                linewidths=1.5,
                linestyles='--'
            )
            ax.clabel(cs_gl,
                      fmt=f'GL={self.guideline:.0f}',
                      fontsize=contour_fontsize,
                      inline=True)

        return fig, ax

    # ------------------------------------------------------------------
    # 3D visualization
    # ------------------------------------------------------------------

    def plot_3d(self, nx, ny, nz, extent,
                geo_model_plot=None,
                threshold=None,
                cmap='plasma',
                opacity=0.5,
                show_guideline_surface=True,
                show_data_points=True):
        """
        Render the kriged concentration plume in a PyVista 3D scene.
        Optionally attach to an existing GemPy plot returned by gpv.plot_3d().

        Parameters
        ----------
        nx, ny, nz : int
            Grid dimensions — must match the grid passed to krige().
        extent : list of 6 floats
            [xmin, xmax, ymin, ymax, zmin, zmax] model extent in metres.
        geo_model_plot : GemPyToVista or None
            If provided, adds the plume to the existing GemPy PyVista scene.
            Pass the return value of gpv.plot_3d() or model.plot_3d().
            If None, opens a standalone PyVista window.
        threshold : float or None
            Minimum concentration to display. Defaults to 10% of guideline
            if set, otherwise 1% of kriged maximum.
        cmap : str
            Matplotlib colormap for the concentration volume.
        opacity : float
            Opacity of the plume mesh (0=transparent, 1=opaque).
        show_guideline_surface : bool
            If True and guideline is set, adds a semi-transparent isosurface
            at the guideline concentration threshold.
        show_data_points : bool
            If True, renders borehole sample locations as spheres coloured
            by measured concentration.
        """
        import pyvista as pv

        self._check_kriged()
        conc_3d, _ = self.get_volumes(nx, ny, nz)
        xmin, xmax, ymin, ymax, zmin, zmax = extent

        # Determine display threshold
        if threshold is None:
            if self.guideline is not None:
                threshold = self.guideline * 0.1
            else:
                threshold = float(conc_3d.max()) * 0.01

        print(f"Building 3D plume mesh (threshold={threshold:.1f} {self.units})...")

        # Build PyVista ImageData grid
        grid_pv            = pv.ImageData()
        grid_pv.dimensions = (nx + 1, ny + 1, nz + 1)
        grid_pv.origin     = (xmin, ymin, zmin)
        grid_pv.spacing    = (
            (xmax - xmin) / nx,
            (ymax - ymin) / ny,
            (zmax - zmin) / nz,
        )
        # Store as cell data for thresholding, and point data for contouring
        grid_pv.cell_data['concentration'] = conc_3d.ravel(order='F')
        grid_pv_pts = grid_pv.cell_data_to_point_data()  # needed for contour

        # Threshold to plume body only
        plume = grid_pv.threshold(value=threshold, scalars='concentration')
        clim  = [threshold, float(conc_3d.max())]

        # Get or create plotter — don't use existing GemPy plotter directly
        # as GemPy may close it; instead build fresh and add GemPy actors later
        if geo_model_plot is not None:
            p = geo_model_plot.p   # attach to existing GemPy scene
        else:
            p = pv.Plotter()
            p.set_background('white')

        # Add plume volume
        p.add_mesh(
            plume,
            cmap=cmap,
            opacity=opacity,
            clim=clim,
            scalar_bar_args={
                'title':      f'{self.name} ({self.units})',
                'vertical':   True,
                'position_x': 0.85,
                'position_y': 0.1,
                'fmt':        '%.0f',
            }
        )

        # Guideline isosurface — use point data grid for contour filter
        if show_guideline_surface and self.guideline is not None:
            print(f"  Adding guideline isosurface at {self.guideline} {self.units}...")
            try:
                iso = grid_pv_pts.contour(
                    isosurfaces=[self.guideline],
                    scalars='concentration'
                )
                p.add_mesh(iso, color='red', opacity=0.25)
            except Exception as e:
                print(f"  Warning: isosurface failed — {e}")

        # Borehole sample points
        if show_data_points and self._x is not None:
            pts   = np.column_stack([self._x, self._y, self._z])
            cloud = pv.PolyData(pts)
            cloud['concentration'] = self._c
            p.add_mesh(
                cloud,
                scalars='concentration',
                cmap=cmap,
                clim=clim,
                render_points_as_spheres=True,
                point_size=10,
                show_scalar_bar=False
            )

        print("Plume mesh added.")

        if geo_model_plot is None:
            p.show()

        return p
