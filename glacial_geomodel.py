"""
wraps GemPy model construction, structural frame setup,
topography, lens injection, and all visualization methods for a glacial
stratigraphy model.

Formations are supplied as an ORDERED list (oldest -> youngest) so the
class supports an arbitrary number of layers. Sand lenses are supplied
as a list of dicts and the class supports an arbitrary number of them.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

import gempy as gp
import gempy_viewer as gpv
import vtk


class GlacialGeoModel:
    """
    Builds and visualizes a GemPy-based glacial stratigraphic model with
    an arbitrary number of formations, optional ellipsoidal sand lens
    injection (any number), and topography masking.
    """

    def __init__(self,
                 project_name,
                 extent,
                 resolution,
                 refinement,
                 surface_points_path,
                 orientations_path,
                 formations,
                 formation_alphas=None,
                 random_seed=42):
        """
        Parameters
        ----------
        formations : list of (name, color) tuples
            ORDERED OLDEST -> YOUNGEST. `name` must match the surface
            name used in the surface_points / orientations CSVs.
            IDs are assigned automatically: 0 is reserved for
            "above surface / no data", formations are numbered
            1..N in the order given.
        formation_alphas : dict {name: alpha} or None
            Per-formation fill opacity for cross sections. Defaults to
            0.85 for all formations if not given.
        """
        self.project_name        = project_name
        self.extent               = extent
        self.resolution            = resolution
        self.refinement            = refinement
        self.surface_points_path   = surface_points_path
        self.orientations_path     = orientations_path
        self.random_seed           = random_seed

        # --- build formation registry -------------------------------------
        # self.formations : {id: (name, color)}  id 0 = above surface
        # self.formation_order : [name, ...] oldest -> youngest (id 1..N)
        # self._name_to_id : {name: id}
        self.formation_order = [name for name, _ in formations]
        self.formations = {0: ('Above surface', '#FFFFFF')}
        self._name_to_id = {}
        for i, (name, color) in enumerate(formations, start=1):
            self.formations[i] = (name, color)
            self._name_to_id[name] = i

        if formation_alphas is None:
            formation_alphas = {}
        self.formation_alphas = {
            self._name_to_id[name]: alpha
            for name, alpha in formation_alphas.items()
            if name in self._name_to_id
        }
        for fid in self.formations:
            self.formation_alphas.setdefault(fid, 0.85)

        np.random.seed(random_seed)

        # Internal state
        self.geo_model   = None
        self.lith_3d     = None
        self._x          = None
        self._y          = None
        self._z          = None
        self._nx         = None
        self._ny         = None
        self._nz         = None
        self._computed   = False
        self._topo_interp = None
        self._lenses      = []   # list of dicts: name, cx,cy,cz, ax,ay,az, color, lens_id

        # Lens IDs start after the highest formation id, so they never
        # collide with stratigraphic formation IDs.
        self._next_lens_id = max(self.formations.keys()) + 1

    # -----------------------------------------------------------------------
    # Model construction
    # -----------------------------------------------------------------------

    def build(self):
        print(f"[1/2] Creating geomodel '{self.project_name}'...")
        self.geo_model = gp.create_geomodel(
            project_name=self.project_name,
            extent=self.extent,
            resolution=self.resolution,
            refinement=self.refinement,
            importer_helper=gp.data.ImporterHelper(
                path_to_surface_points=self.surface_points_path,
                path_to_orientations=self.orientations_path,
            )
        )

        # Adjust interpolation parameters after model creation, before compute
        setattr(self.geo_model.interpolation_options.kernel_options, 'range', 3.5)
        self.geo_model.interpolation_options.kernel_options.gi_res = 0.1
        self.geo_model.interpolation_options.kernel_options.i_res = 4.0

        print(f"[2/2] Setting up structural frame...")
        self._setup_structural_frame()

        print("Computing model...")
        gp.compute_model(self.geo_model)

        print("Build complete.")
        return self

    def _setup_structural_frame(self):
        """
        Build one ERODE structural group per formation, in the order
        given in self.formation_order (oldest first = group_index 0).
        Supports any number of formations.
        """
        default_group = self.geo_model.structural_frame.get_group_by_name(
            "default_formation")

        elements_by_name = {}
        for name in self.formation_order:
            elem = self.geo_model.structural_frame.get_element_by_name(name)
            if elem is None:
                raise ValueError(
                    f"Formation '{name}' not found in structural frame. "
                    f"Check that it matches a surface name in your "
                    f"surface_points/orientations CSVs."
                )
            elements_by_name[name] = elem
            default_group.elements.remove(elem)

        for group_index, name in enumerate(self.formation_order):
            gp.add_structural_group(
                model=self.geo_model,
                group_index=group_index,
                structural_group_name=f"{name}_Series",
                elements=[elements_by_name[name]],
                structural_relation=gp.data.StackRelationType.ERODE
            )

        gp.remove_structural_group_by_name(
            model=self.geo_model,
            group_name="default_formation"
        )

        print(self.geo_model.structural_frame)

    def add_topography_random(self, fractal_dimension=1.5, d_z=None,
                              topography_resolution=None):
        self._check_built()
        kwargs = dict(grid=self.geo_model.grid, fractal_dimension=fractal_dimension)
        if d_z is not None:
            kwargs['d_z'] = np.array(d_z)
        if topography_resolution is not None:
            kwargs['topography_resolution'] = np.array(topography_resolution)
        print("Adding random topography...")
        gp.set_topography_from_random(**kwargs)
        print("Topography added.")
        return self

    def add_topography_from_file(self, filepath):
        self._check_built()
        gp.set_topography_from_file(grid=self.geo_model.grid, filepath=filepath)
        return self

    def compute(self):
        """
        Extract the lith_3d volume from the already-computed GemPy model
        and apply topography masking. (gp.compute_model is called once,
        inside build().)
        """
        self._check_built()
        nx, ny, nz = self.resolution
        print(f"[1/3] Extracting lithology block "
              f"({nx}x{ny}x{nz} = {nx*ny*nz:,} voxels)...")
        nx, ny, nz    = self.geo_model.grid.regular_grid.resolution
        self._nx, self._ny, self._nz = nx, ny, nz

        lith_block    = self.geo_model.solutions.raw_arrays.lith_block
        self.lith_3d  = lith_block.reshape((nx, ny, nz))

        vals          = self.geo_model.grid.regular_grid.values
        self._x       = vals[:, 0].reshape(nx, ny, nz)
        self._y       = vals[:, 1].reshape(nx, ny, nz)
        self._z       = vals[:, 2].reshape(nx, ny, nz)

        print("[2/3] Applying topography mask...")
        self._apply_topography_mask()
        print("[3/3] Done.")
        self._computed = True
        return self

    def _apply_topography_mask(self):
        """Zero out voxels above the topography surface and store interpolator."""
        self._topo_interp = None
        try:
            topo_xyz          = self.geo_model.grid.topography.values
            self._topo_interp = LinearNDInterpolator(topo_xyz[:, :2], topo_xyz[:, 2])
            xy_x              = self._x[:, :, 0]
            xy_y              = self._y[:, :, 0]
            topo_elev         = self._topo_interp(xy_x, xy_y)

            for k in range(self._nz):
                z_slice    = self._z[:, :, k]
                above_topo = (z_slice > topo_elev) | np.isnan(topo_elev)
                self.lith_3d[:, :, k][above_topo] = 0
        except Exception as e:
            print(f"Warning: topography masking skipped — {e}")

    # -----------------------------------------------------------------------
    # Lens injection — supports any number of lenses
    # -----------------------------------------------------------------------

    def add_lens(self, cx, cy, cz, ax, ay, az, name=None, color='#C8A882'):
        """
        Inject an ellipsoidal sand lens into the lith_3d volume and
        overwrite the corresponding scalar field cells so the lens
        boundary is reflected in the scalar field contours.

        Each call adds ONE lens with its own auto-assigned ID, so any
        number of lenses can be added. Lens IDs never collide with
        formation IDs.

        Parameters
        ----------
        cx, cy, cz : float
            Ellipsoid centre coordinates (metres).
        ax, ay, az : float
            Ellipsoid semi-axes in x, y, z (metres).
        name : str or None
            Label for legends / 3D view. Defaults to "Lens N".
        color : str
            Hex color for fill and 3D mesh.
        """
        self._check_computed()

        lens_id = self._next_lens_id
        self._next_lens_id += 1
        if name is None:
            name = f"Lens {lens_id}"

        print(f"Injecting lens '{name}' (ID={lens_id}) at ({cx}, {cy}, {cz}) "
              f"semi-axes ({ax}, {ay}, {az})...")

        # Build ellipsoid mask
        inside = (
            ((self._x - cx)**2 / ax**2) +
            ((self._y - cy)**2 / ay**2) +
            ((self._z - cz)**2 / az**2)
        ) <= 1.0
        n_voxels = int(inside.sum())

        # Inject into lith block
        self.lith_3d[inside] = lens_id

        # Register lens as a pseudo-formation so it's included in legends,
        # color lookups, and alpha control like any other unit.
        self.formations[lens_id] = (name, color)
        self.formation_alphas.setdefault(lens_id, 0.90)

        # Store lens parameters for 3D rendering / analytical outlines
        self._lenses.append(dict(name=name, cx=cx, cy=cy, cz=cz,
                                  ax=ax, ay=ay, az=az,
                                  color=color, lens_id=lens_id))

        # Overwrite scalar field values inside the lens so contact contours
        # don't draw through the lens body.
        sf_matrix = self.geo_model.solutions.raw_arrays.scalar_field_matrix
        for sf_idx in range(sf_matrix.shape[0]):
            sf_3d = sf_matrix[sf_idx].reshape(self._nx, self._ny, self._nz)
            push_val = sf_3d.max() + 1.0
            sf_3d[inside] = push_val
            sf_matrix[sf_idx] = sf_3d.flatten()

        print(f"  Painted {n_voxels:,} voxels.")
        return self

    @property
    def lens_ids(self):
        """List of all lens IDs currently injected."""
        return [lens['lens_id'] for lens in self._lenses]

    # -----------------------------------------------------------------------
    # Visualization — cross sections
    # -----------------------------------------------------------------------

    def plot_section(self, axis, coordinate, title=None, plot_resolution=500):
        self._check_computed()
        xmin, xmax, ymin, ymax, zmin, zmax = self.extent
        nx, ny, nz = self._nx, self._ny, self._nz

        x_coords = np.linspace(xmin, xmax, nx)
        y_coords = np.linspace(ymin, ymax, ny)
        z_coords = np.linspace(zmin, zmax, nz)

        if axis == 'x':
            idx         = int((coordinate - xmin) / (xmax - xmin) * nx)
            idx         = np.clip(idx, 0, nx - 1)
            x_val       = x_coords[idx]
            h_coords    = np.linspace(ymin, ymax, plot_resolution)
            v_coords    = np.linspace(zmin, zmax, plot_resolution)
            HH, VV      = np.meshgrid(h_coords, v_coords)
            pts         = np.column_stack([np.full(HH.size, x_val), HH.ravel(), VV.ravel()])
            h_extent    = [ymin, ymax, zmin, zmax]
            xlabel      = 'Y (m)'
            coord_label = f'X = {x_val:.0f} m'
            h_linspace  = np.linspace(ymin, ymax, self._ny)
            v_linspace  = np.linspace(zmin, zmax, self._nz)
        else:
            idx         = int((coordinate - ymin) / (ymax - ymin) * ny)
            idx         = np.clip(idx, 0, ny - 1)
            y_val       = y_coords[idx]
            h_coords    = np.linspace(xmin, xmax, plot_resolution)
            v_coords    = np.linspace(zmin, zmax, plot_resolution)
            HH, VV      = np.meshgrid(h_coords, v_coords)
            pts         = np.column_stack([HH.ravel(), np.full(HH.size, y_val), VV.ravel()])
            h_extent    = [xmin, xmax, zmin, zmax]
            xlabel      = 'X (m)'
            coord_label = f'Y = {y_val:.0f} m'
            h_linspace  = np.linspace(xmin, xmax, self._nx)
            v_linspace  = np.linspace(zmin, zmax, self._nz)

        # ── fill: interpolate lith_3d onto section plane ──────────────────
        # all_ids now includes formations AND any injected lenses
        all_ids = sorted(self.formations.keys())
        masks   = []
        for lid in all_ids:
            binary = (self.lith_3d == lid).astype(float)
            interp = RegularGridInterpolator(
                (x_coords, y_coords, z_coords),
                binary, method='linear',
                bounds_error=False, fill_value=0.0
            )
            masks.append(interp(pts).reshape(plot_resolution, plot_resolution))

        mapped = np.argmax(np.stack(masks, axis=0), axis=0).astype(float)

        rgba_colors = []
        for lid in all_ids:
            r, g, b, _ = mcolors.to_rgba(self.formations[lid][1])
            alpha = 0.0 if lid == 0 else self.formation_alphas.get(lid, 0.85)
            rgba_colors.append((r, g, b, alpha))
        cmap_disc = ListedColormap(rgba_colors)

        # argmax gives an index into all_ids, not the lid itself —
        # remap so the colormap lines up correctly with sparse lens IDs.
        id_to_pos = {lid: pos for pos, lid in enumerate(all_ids)}
        # masks were built in all_ids order already, so argmax position
        # IS the position in all_ids — mapped is already correct.

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.set_facecolor('#F5F5F5')
        ax.imshow(
            mapped,
            origin='lower', aspect='auto', extent=h_extent,
            cmap=cmap_disc, vmin=-0.5, vmax=len(all_ids) - 0.5,
            interpolation='bilinear', zorder=2
        )

        # ── contact lines: scalar field contours (formations only) ────────
        sf_matrix = self.geo_model.solutions.raw_arrays.scalar_field_matrix
        sf_at_sp  = self.geo_model.solutions.scalar_field_at_surface_points
        groups    = self.geo_model.structural_frame.structural_groups

        sp_idx = 0
        for sf_idx, group in enumerate(groups):
            sf_3d = sf_matrix[sf_idx].reshape(self._nx, self._ny, self._nz)
            sf_slice = sf_3d[idx, :, :] if axis == 'x' else sf_3d[:, idx, :]

            for elem in group.elements:
                level = float(sf_at_sp[sp_idx])
                sp_idx += 1
                if sf_slice.min() < level < sf_slice.max():
                    ax.contour(
                        h_linspace, v_linspace, sf_slice.T,
                        levels=[level], colors='black',
                        linewidths=1.2, alpha=0.9, zorder=3
                    )

        # ── lens outlines: contour the binary lens masks directly ─────────
        for lid in self.lens_ids:
            binary = (self.lith_3d == lid).astype(float)
            interp = RegularGridInterpolator(
                (x_coords, y_coords, z_coords),
                binary, method='linear',
                bounds_error=False, fill_value=0.0
            )
            lens_slice = interp(pts).reshape(plot_resolution, plot_resolution)
            if lens_slice.max() > 0.1:
                ax.contour(
                    h_coords, v_coords, lens_slice,
                    levels=[0.5], colors='black',
                    linewidths=1.0, alpha=0.9, zorder=3
                )

        # ── topography ──────────────────────────────────────────────────
        if self._topo_interp is not None:
            if axis == 'x':
                topo_profile = self._topo_interp(np.full(plot_resolution, x_val), h_coords)
            else:
                topo_profile = self._topo_interp(h_coords, np.full(plot_resolution, y_val))
            ax.fill_between(h_coords, topo_profile, zmax, color='white', alpha=0.0, zorder=4)
            ax.plot(h_coords, topo_profile, color='black', linewidth=1.5, zorder=5)

        # ── labels and legend ──────────────────────────────────────────────
        title_str = title or f'Cross Section — {coord_label}'
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Z (m)', fontsize=11)
        ax.set_title(f'{title_str} ({coord_label})', fontsize=13, fontweight='bold')
        ax.set_xlim(h_extent[0], h_extent[1])
        ax.set_ylim(h_extent[2], h_extent[3])
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.4, color='grey', zorder=1)

        # Legend: all real formations (skip id 0) + lenses, in stratigraphic
        # order. Lenses are deduplicated by name so multiple lenses with the
        # same name/color only get one legend entry.
        patches = []
        for lid in all_ids:
            if lid == 0:
                continue
            fname, fcolor = self.formations[lid]
            patches.append(mpatches.Patch(
                facecolor=fcolor, edgecolor='k', linewidth=0.5,
                label=fname, alpha=self.formation_alphas.get(lid, 0.85)
            ))
        # collapse duplicate lens legend entries (same label)
        seen = set()
        dedup_patches = []
        for p in patches:
            if p.get_label() in seen:
                continue
            seen.add(p.get_label())
            dedup_patches.append(p)

        ax.legend(handles=dedup_patches, loc='upper right', fontsize=9, framealpha=0.9)
        plt.tight_layout()
        return fig, ax

    # -----------------------------------------------------------------------
    # Visualization — GemPy native / topography
    # -----------------------------------------------------------------------

    def plot_topography_map(self):
        self._check_computed()
        if self._topo_interp is None:
            print("No topography loaded.")
            return
        xmin, xmax, ymin, ymax, _, _ = self.extent
        xi = np.linspace(xmin, xmax, 200)
        yi = np.linspace(ymin, ymax, 200)
        XX, YY = np.meshgrid(xi, yi)
        ZZ = self._topo_interp(XX, YY)

        fig, ax = plt.subplots(figsize=(8, 6))
        cf = ax.contourf(XX, YY, ZZ, levels=20, cmap='terrain')
        ax.contour(XX, YY, ZZ, levels=20, colors='k', linewidths=0.4, alpha=0.5)
        plt.colorbar(cf, ax=ax, label='Elevation (m)')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Topography')
        plt.tight_layout()
        return fig, ax

    def plot_3d(self, show_surfaces=True, show_data=True,
                show_topography=True, image=False):
        self._check_computed()
        import pyvista as pv

        gv = gpv.plot_3d(
            model=self.geo_model,
            show_surfaces=show_surfaces,
            show_data=show_data,
            show_topography=show_topography,
            image=True
        )

        plotter = pv.Plotter(off_screen=image)
        plotter.set_background('white')

        actors = {}

        # ── formation surfaces (any number) ────────────────────────────
        if show_surfaces:
            for name, mesh in gv.surface_poly.items():
                if name in ('topography', 'topography_cont'):
                    continue
                color = '#888888'
                if name in self._name_to_id:
                    fid = self._name_to_id[name]
                    color = self.formations[fid][1]
                actor = plotter.add_mesh(
                    mesh, color=color, opacity=0.85,
                    smooth_shading=True, label=name
                )
                actors[name] = actor

        # ── topography ──────────────────────────────────────────────────
        if show_topography and 'topography' in gv.surface_poly:
            actor = plotter.add_mesh(
                gv.surface_poly['topography'],
                color='tan', opacity=0.7, smooth_shading=True
            )
            actors['topography'] = actor

        # ── input surface points ────────────────────────────────────────
        if show_data:
            try:
                sp = self.geo_model.surface_points_copy.df
                pts = pv.PolyData(sp[['X', 'Y', 'Z']].values)
                plotter.add_mesh(pts, color='red', point_size=8,
                                 render_points_as_spheres=True,
                                 label='Surface points')
            except Exception as e:
                print(f"  Warning: could not plot surface points — {e}")

        # ── sand lenses (any number) ────────────────────────────────────
        for lens in self._lenses:
            sphere = pv.Sphere(radius=1.0, theta_resolution=32, phi_resolution=32)
            sphere.points[:, 0] = sphere.points[:, 0] * lens['ax'] + lens['cx']
            sphere.points[:, 1] = sphere.points[:, 1] * lens['ay'] + lens['cy']
            sphere.points[:, 2] = sphere.points[:, 2] * lens['az'] + lens['cz']
            actor_key = f"lens_{lens['lens_id']}"
            actor = plotter.add_mesh(
                sphere, color=lens['color'], opacity=0.85,
                smooth_shading=True, label=lens['name']
            )
            actors[actor_key] = actor

        # ── global clipping plane ───────────────────────────────────────
        def clip_callback(normal, origin):
            for actor in actors.values():
                actor.GetMapper().RemoveAllClippingPlanes()
                vtk_plane = vtk.vtkPlane()
                vtk_plane.SetOrigin(origin)
                vtk_plane.SetNormal(normal)
                collection = vtk.vtkPlaneCollection()
                collection.AddItem(vtk_plane)
                actor.GetMapper().SetClippingPlanes(collection)
            plotter.render()

        plotter.add_plane_widget(
            callback=clip_callback,
            normal='x',
            bounds=plotter.bounds,
            factor=1.25,
            implicit=False,
            pass_widget=False
        )

        # ── per-formation / per-lens opacity sliders ────────────────────
        slider_pos_y   = 0.05
        slider_spacing = 0.06

        for key, actor in actors.items():
            if key in self._name_to_id:
                display_name = self.formations[self._name_to_id[key]][0]
            elif key.startswith('lens_'):
                lens_id = int(key.split('_')[1])
                display_name = self.formations[lens_id][0]
            elif key == 'topography':
                display_name = 'Topography'
            else:
                display_name = key

            def make_callback(a):
                def callback(value):
                    a.GetProperty().SetOpacity(value)
                    plotter.render()
                return callback

            plotter.add_slider_widget(
                callback=make_callback(actor),
                rng=[0.0, 1.0],
                value=actor.GetProperty().GetOpacity(),
                title=display_name,
                pointa=(0.02, slider_pos_y),
                pointb=(0.22, slider_pos_y),
                style='modern',
                title_height=0.015,
                fmt='%.2f'
            )
            slider_pos_y += slider_spacing

        # ── bounds ───────────────────────────────────────────────────────
        plotter.show_bounds(
            grid='front', location='outer', ticks='both', font_size=10,
            xlabel='Easting (m)', ylabel='Northing (m)', zlabel='Elevation (m)'
        )
        plotter.add_legend(bcolor='white', border=True, size=(0.2, 0.2))

        if not image:
            plotter.show()
        else:
            return plotter.screenshot(return_img=True)

        return plotter

    # -----------------------------------------------------------------------
    # Accessors
    # -----------------------------------------------------------------------

    @property
    def grid_xyz(self):
        self._check_computed()
        return self.geo_model.grid.regular_grid.values

    @property
    def dims(self):
        self._check_computed()
        return self._nx, self._ny, self._nz

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _check_built(self):
        if self.geo_model is None:
            raise RuntimeError("Call build() first.")

    def _check_computed(self):
        if not self._computed:
            raise RuntimeError("Call compute() first.")

    def __repr__(self):
        state = 'computed' if self._computed else 'not computed'
        return (f"GlacialGeoModel(project='{self.project_name}', "
                f"extent={self.extent}, resolution={self.resolution}, "
                f"formations={self.formation_order}, "
                f"n_lenses={len(self._lenses)}, {state})")
