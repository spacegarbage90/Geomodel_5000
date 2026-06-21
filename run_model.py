from glacial_geomodel import GlacialGeoModel
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Formations — ORDERED OLDEST TO YOUNGEST (deposition/erosion order).
# Each entry: (formation_name, hex_color)
# formation_name must exactly match the surface name in your
# surface_points / orientations CSVs.
# ---------------------------------------------------------------------------
FORMATIONS = [
    ('glacio_lacustrine_clay',  '#4A9B8E'),
    ('moraine',                 '#7B2D2D'),   # youngest
]

# Optional per-formation fill alpha for cross sections (defaults to 0.85)
FORMATION_ALPHAS = {
    'glacio_lacustrine_clay': 0.85,
    'moraine':                0.85,
}

# ---------------------------------------------------------------------------
# Sand lenses — any number, each is an ellipsoid.
# cx, cy, cz : centre (m)
# ax, ay, az : semi-axes (m)
# name       : label used in legends / 3D view
# color      : hex color for fill and 3D mesh
# ---------------------------------------------------------------------------
LENSES = [
    dict(name='Eastern lens 1', cx=750, cy=752, cz=0,  ax=120, ay=60, az=15, color='#C8A882'),
    dict(name='Eastern lens 2', cx=600, cy=752, cz=10, ax=100, ay=50, az=12, color='#C8A882'),
    dict(name='Western lens 1', cx=300, cy=350, cz=10, ax=110, ay=55, az=13, color='#C8A882'),
]

model = GlacialGeoModel(
    project_name='Glacial_SandLenses',
    extent=[0, 1200, 0, 1200, -150, 250],
    resolution=[100, 100, 75],
    refinement=5,
    surface_points_path=r'v1\surface_points.csv',
    orientations_path=r'v1\orientations.csv',
    formations=FORMATIONS,
    formation_alphas=FORMATION_ALPHAS,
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
