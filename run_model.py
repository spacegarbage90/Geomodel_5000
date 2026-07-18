from glacial_geomodel import GlacialGeoModel
import matplotlib.pyplot as plt

project_name = -'Glacial_SandLenses'

surface_points_path = r"C:\Users\ewestad\Documents\Geomodel_5000\Geomodel_5000\SampleData\surface_points.csv"
orientations_path = r"C:\Users\ewestad\Documents\Geomodel_5000\Geomodel_5000\SampleData\orientations.csv"

# ---------------------------------------------------------------------------
# Formations — ORDERED OLDEST TO YOUNGEST (deposition/erosion order).
# Each entry: (formation_name, hex_color)
# formation_name must exactly match the surface name in your
# surface_points / orientations CSVs.
# ---------------------------------------------------------------------------
df=pd.read_csv(surface_points_path)
Formations = sorted(df['surface'].dropna().unique().tolist())

# ---------------------------------------------------------------------------
# Sand lenses — any number, each is an ellipsoid.
# cx, cy, cz : centre (m)
# ax, ay, az : semi-axes (m)
# name       : label used in legends / 3D view
# color      : hex color for fill and 3D mesh
# ---------------------------------------------------------------------------

model = GlacialGeoModel(
    project_name=project_name,
    extent=[0, 1200, 0, 1200, -150, 250],
    resolution=[100, 100, 75],
    refinement=5,
    surface_points_path=surface_points_path,
    orientations_path=orientations_path,
    formations=FORMATIONS,
)

model.build()
model.add_topography_random()
model.compute()

for lens in LENSES:
    model.add_lens(**lens)

fig, ax = model.plot_section('y', 752, title='E-W Section — Eastern Lens Cluster')
fig2, ax2 = model.plot_section('x', 400, title='N-S Section — Western Lens Cluster')

model.plot_3d()

plt.show(block=True)
