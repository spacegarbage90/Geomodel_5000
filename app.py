"""
app.py  —  Glacial Geomodel Drillhole GUI
==========================================
Tabs: Collars | Intervals | Formations | 3D View

Run:
    python app.py
then open http://127.0.0.1:8050
"""

import io
import json
import threading
import traceback
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import (
    Dash, dcc, html, dash_table, Input, Output, State,
    callback_context, no_update, ALL,
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_COLOURS = [
    '#6baed6', '#74c476', '#fd8d3c', '#9e9ac8',
    '#f768a1', '#41b6c4', '#fe9929', '#a1d99b',
    '#bcbddc', '#fc8d59', '#78c679', '#fb6a4a',
]

# ---------------------------------------------------------------------------
# Canonical schema — everything downstream assumes these names.
# (canonical_name, label shown in the mapping card, required?, numeric?)
# ---------------------------------------------------------------------------

COLLAR_FIELDS = [
    ('HoleID',      'Hole name',    True,  False),
    ('Easting',     'Easting',      True,  True),
    ('Northing',    'Northing',     True,  True),
    ('Elevation',   'Ground elev.', True,  True),
]

INTERVAL_FIELDS = [
    ('HoleID',      'Hole name',    True,  False),
    ('From',        'Depth from',   True,  True),
    ('To',          'Depth to',     True,  True),
    ('Lithology',   'Geology code', True,  False),
    ('Description', 'Description',  False, False),
]

FIELD_SETS = {'collars': COLLAR_FIELDS, 'intervals': INTERVAL_FIELDS}

ALIASES = {
    'HoleID':      ['hole id', 'holeid', 'hole name', 'borehole name', 'borehole',
                    'bh id', 'bh', 'well id', 'well', 'name', 'id', 'Point Name'],
    'Easting':     ['easting', 'east', 'utm e', 'x', 'xcoord', 'longitude', 'lon'],
    'Northing':    ['northing', 'north', 'utm n', 'y', 'ycoord', 'latitude', 'lat'],
    'Elevation':   ['ground elevation', 'ground elev', 'ground', 'elevation',
                    'elev', 'collar z', 'z', 'toc'],
    'From':        ['depth from', 'from depth', 'from', 'top', 'start'],
    'To':          ['depth to', 'to depth', 'to', 'base', 'bottom', 'end'],
    'Lithology':   ['geology code', 'geo code', 'geol code', 'lith code', 'code',
                    'lithology', 'lith', 'unit'],
    'Description': ['description', 'desc', 'lith desc', 'log', 'remarks', 'comments'],
}


def _norm(s):
    return ' '.join(str(s).strip().lower().replace('_', ' ').split())


def guess_column(columns, field):
    """Best-guess source column for a canonical field: exact match, then substring."""
    lookup = {_norm(c): c for c in columns}
    for alias in ALIASES.get(field, []):
        if _norm(alias) in lookup:
            return lookup[_norm(alias)]
    for alias in ALIASES.get(field, []):
        for nc, orig in lookup.items():
            if _norm(alias) in nc:
                return orig
    return None


# Global model state (lives between callbacks in the server process)
_model_state = {
    'model':   None,      # GlacialGeoModel instance
    'running': False,
    'status':  'idle',    # idle | running | done | error
    'log':     [],
}

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = Dash(__name__, suppress_callback_exceptions=True)
app.title = 'Geomodel GUI'

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

BG     = "#eef0f6"
BG2    = '#131929'
BG3    = '#1a1f2e'
BORDER = '#2e3550'
TEXT   = '#c8d4e8'
DIM    = '#8a9ab5'
BLUE   = '#63b3ed'
GREEN  = '#4caf50'
MONO   = 'monospace'

def ts(selected=False):
    b = {'padding': '10px 22px', 'fontSize': '0.85rem', 'fontFamily': MONO,
         'letterSpacing': '0.05em', 'background': BG3, 'color': DIM,
         'border': 'none', 'borderBottom': f'2px solid transparent'}
    if selected:
        b.update({'color': BLUE, 'borderBottom': f'2px solid {BLUE}'})
    return b

TABLE_STYLE = dict(
    style_table={'overflowX': 'auto', 'border': f'1px solid {BORDER}'},
    style_header={'backgroundColor': BG3, 'color': DIM, 'fontFamily': MONO,
                  'fontSize': '0.78rem', 'fontWeight': '600',
                  'borderBottom': f'1px solid {BORDER}'},
    style_cell={'backgroundColor': BG, 'color': TEXT, 'fontFamily': MONO,
                'fontSize': '0.82rem', 'border': f'1px solid #1e2840',
                'padding': '6px 10px'},
    style_data_conditional=[
        {'if': {'row_index': 'odd'}, 'backgroundColor': BG2},
    ],
)

def btn(label, id_, colour=BLUE, bg='#1e3a5f', border='#2e5590'):
    return html.Button(label, id=id_, n_clicks=0, style={
        'background': bg, 'color': colour, 'border': f'1px solid {border}',
        'borderRadius': '4px', 'padding': '8px 18px', 'cursor': 'pointer',
        'fontFamily': MONO, 'fontSize': '0.82rem',
    })

def label(text):
    return html.Label(text, style={'color': DIM, 'fontSize': '0.78rem',
                                   'fontFamily': MONO, 'marginBottom': '4px'})

def inp(id_, val='', width='100%', **kw):
    return dcc.Input(id=id_, value=val, style={
        'background': BG2, 'color': TEXT, 'border': f'1px solid {BORDER}',
        'borderRadius': '4px', 'padding': '6px 10px', 'fontFamily': MONO,
        'fontSize': '0.82rem', 'width': width,
    }, **kw)

def card(children, **style):
    base = {'background': BG2, 'border': f'1px solid #1e2840',
            'borderRadius': '6px', 'padding': '16px', 'marginBottom': '16px'}
    base.update(style)
    return html.Div(children, style=base)

def h4(text):
    return html.H4(text, style={'color': DIM, 'fontWeight': 400,
                                'fontFamily': MONO, 'marginBottom': '12px',
                                'marginTop': 0})

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

app.layout = html.Div([
    # Stores
    dcc.Store(id='store-collars'),
    dcc.Store(id='store-intervals'),
    dcc.Store(id='store-formations'),
    dcc.Store(id='store-model-extent'),   # [xmin,xmax,ymin,ymax,zmin,zmax]
    dcc.Store(id='store-load-token', data=0),   # ← add: bumps on every successful load

    # Polling interval for model run status
    dcc.Interval(id='interval-poll', interval=1500, disabled=True),
    # Independent lithology colour store
    dcc.Store(id='store-lith-colours', data=None),

    # Header
    html.Div([
        html.H2('Geomodel — Drillhole Manager',
                style={'margin': 0, 'color': '#e8e8e8', 'fontWeight': 300,
                       'letterSpacing': '0.04em', 'fontSize': '1.25rem'}),
    ], style={'background': BG3, 'padding': '14px 24px',
              'borderBottom': f'1px solid {BORDER}'}),

    # File loader
    html.Div([
        html.Div([
            label('Collars CSV'),
            dcc.Upload(id='upload-collars',
                       children=html.Div(['Drop or ', html.A('select collars.csv')]),
                       style={'borderRadius': '4px', 'border': f'1px dashed {BORDER}',
                              'padding': '10px 16px', 'cursor': 'pointer',
                              'color': BLUE, 'fontSize': '0.82rem',
                              'fontFamily': MONO, 'background': BG2}),
        ], style={'flex': 1, 'marginRight': '16px'}),
        html.Div([
            label('Intervals CSV'),
            dcc.Upload(id='upload-intervals',
                       children=html.Div(['Drop or ', html.A('select intervals.csv')]),
                       style={'borderRadius': '4px', 'border': f'1px dashed {BORDER}',
                              'padding': '10px 16px', 'cursor': 'pointer',
                              'color': BLUE, 'fontSize': '0.82rem',
                              'fontFamily': MONO, 'background': BG2}),
        ], style={'flex': 1}),
        html.Div([
            html.Div(' ', style={'marginBottom': '18px', 'fontSize': '0.78rem'}),
            btn('Load Sample Data', 'btn-sample'),
        ], style={'flex': '0 0 auto', 'marginLeft': '16px'}),
    ], style={'display': 'flex', 'alignItems': 'flex-end',
              'padding': '16px 24px 0', 'background': BG}),

    # Column mapping card — appears once a file is dropped
    html.Div(id='mapping-card', style={'padding': '0 24px', 'background': BG}),

    html.Div(id='load-status', style={
        'padding': '6px 24px', 'fontSize': '0.78rem',
        'fontFamily': MONO, 'color': GREEN, 'background': BG,
    }),

    dcc.Tabs(id='tabs', value='tab-collars', children=[
        dcc.Tab(label='COLLARS',    value='tab-collars',
                style=ts(), selected_style=ts(True)),
        dcc.Tab(label='INTERVALS',  value='tab-intervals',
                style=ts(), selected_style=ts(True)),
        dcc.Tab(label='FORMATIONS', value='tab-formations',
                style=ts(), selected_style=ts(True)),
        dcc.Tab(label='3D VIEW',    value='tab-3d',
                style=ts(), selected_style=ts(True)),
    ], style={'background': BG3, 'borderBottom': f'1px solid {BORDER}'}),

    html.Div(id='tab-content',
             style={'padding': '20px 24px', 'background': BG, 'minHeight': '80vh'}),

], style={'background': BG, 'minHeight': '100vh',
          'fontFamily': 'Inter, system-ui, sans-serif'})


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def parse_upload(contents, filename=''):
    """Decode a dcc.Upload payload into a raw DataFrame. CSV or Excel."""
    import base64, io
    _, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    if str(filename).lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(io.BytesIO(decoded))
    else:
        df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
    df.columns = [str(c).strip() for c in df.columns]
    return df

def read_store(data):
    """Deserialize a dcc.Store payload written with df.to_json(orient='split')."""
    return pd.read_json(io.StringIO(data), orient='split')

# Back-compat alias
parse_csv = parse_upload


def apply_column_map(raw_df, mapping, fields, table_label):
    """
    Rename mapped source columns to canonical names and coerce numerics.
    `mapping` is {canonical_name: source_column}; unmapped optional fields are skipped.
    """
    missing = [lbl for name, lbl, req, _ in fields if req and not mapping.get(name)]
    if missing:
        raise ValueError(f'{table_label}: no column chosen for {", ".join(missing)}')

    chosen = {name: mapping[name] for name, *_ in fields if mapping.get(name)}
    used = list(chosen.values())
    dupes = sorted({c for c in used if used.count(c) > 1})
    if dupes:
        raise ValueError(f'{table_label}: column {dupes} mapped to more than one field')
    unknown = [c for c in used if c not in raw_df.columns]
    if unknown:
        raise ValueError(f'{table_label}: column {unknown} not in file')

    out = raw_df[used].copy()
    out.columns = list(chosen.keys())
    for name, _lbl, _req, numeric in fields:
        if numeric and name in out.columns:
            out[name] = pd.to_numeric(out[name], errors='coerce')
    if 'HoleID' in out.columns:
        out['HoleID'] = out['HoleID'].astype(str).str.strip()
    return out


def validate_loaded(col, ivl):
    """Return a list of human-readable warnings. Never raises."""
    warn = []
    if col.empty or ivl.empty:
        return warn
    orphans = sorted(set(ivl['HoleID']) - set(col['HoleID']))
    if orphans:
        warn.append(f'{len(orphans)} logged hole(s) with no collar: {orphans[:4]}')
    nolog = sorted(set(col['HoleID']) - set(ivl['HoleID']))
    if nolog:
        warn.append(f'{len(nolog)} collar(s) with no lithology: {nolog[:4]}')
    if col['HoleID'].duplicated().any():
        dups = sorted(col.loc[col['HoleID'].duplicated(), 'HoleID'].unique())
        warn.append(f'duplicate collar hole ID(s): {dups[:4]}')
    for name, lbl, _req, numeric in COLLAR_FIELDS:
        if numeric and col[name].isna().any():
            warn.append(f"collars '{lbl}' has {int(col[name].isna().sum())} blank/non-numeric value(s)")
    bad = ivl[ivl['To'] <= ivl['From']]
    if len(bad):
        warn.append(f'{len(bad)} interval(s) with depth to <= depth from')
    return warn


def load_sample():
    import os
    base = os.path.dirname(os.path.abspath(__file__))
    col = pd.read_csv(os.path.join(base, 'collars.csv'))
    ivl = pd.read_csv(os.path.join(base, 'intervals.csv'))
    if 'Formation' not in ivl.columns:
        ivl['Formation'] = ''
    ivl['Formation'] = ivl['Formation'].fillna('')
    return col, ivl


def default_formations_config(intervals_df):
    existing = [f for f in intervals_df['Formation'].unique() if f]
    out = []
    for i, name in enumerate(existing):
        is_lens = any(kw in name.lower() for kw in ('sand', 'lens', 'gravel'))
        out.append({
            'name':     name,
            'colour':   DEFAULT_COLOURS[i % len(DEFAULT_COLOURS)],
            'type':     'Lens' if is_lens else 'GemPy',
            'relation': 'ERODE',
            'enabled':  True,
            'order':    i,
        })
    return out


def surface_points_from_intervals(intervals_df, collars_df):
    """
    Extract top-contact surface points for each GemPy formation.
    Returns DataFrame with columns: X, Y, Z, formation
    """
    ivl = intervals_df.copy()
    ivl['Formation'] = ivl['Formation'].fillna('')
    ivl = ivl[ivl['Formation'] != '']

    merged = ivl.merge(collars_df[['HoleID', 'Easting', 'Northing', 'Elevation']],
                       on='HoleID', how='left')
    merged['Z'] = merged['Elevation'] - merged['From']   # top contact elevation

    sp = merged[['Easting', 'Northing', 'Z', 'Formation']].copy()
    sp.columns = ['X', 'Y', 'Z', 'formation']
    return sp.dropna(subset=['X', 'Y', 'Z'])


def compute_model_extent(collars_df, intervals_df):
    """Compute a sensible model extent from the data."""
    pad_xy = 100
    xmin = collars_df['Easting'].min()  - pad_xy
    xmax = collars_df['Easting'].max()  + pad_xy
    ymin = collars_df['Northing'].min() - pad_xy
    ymax = collars_df['Northing'].max() + pad_xy
    elev_max = collars_df['Elevation'].max() + 20
    max_depth = intervals_df.groupby('HoleID')['To'].max()
    elev_min = (collars_df.set_index('HoleID')['Elevation'] - max_depth).min() - 20
    return [float(xmin), float(xmax),
            float(ymin), float(ymax),
            float(elev_min), float(elev_max)]


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def _map_row(table, fields, columns):
    """One table's worth of field → column dropdowns."""
    cells = []
    for name, lbl, req, _num in fields:
        cells.append(html.Div([
            label(f'{lbl}{" *" if req else ""}'),
            dcc.Dropdown(
                id={'type': 'colmap', 'table': table, 'field': name},
                options=[{'label': c, 'value': c} for c in columns],
                value=guess_column(columns, name),
                clearable=not req,
                placeholder='—',
                style={'background': BG2, 'color': '#111', 'border': f'1px solid {BORDER}',
                       'fontFamily': MONO, 'fontSize': '0.78rem'},
            ),
        ], style={'flex': 1, 'minWidth': '150px', 'marginRight': '10px'}))
    return html.Div(cells, style={'display': 'flex', 'flexWrap': 'wrap',
                                  'alignItems': 'flex-end'})


@app.callback(
    Output('mapping-card', 'children'),
    Input('upload-collars',   'contents'),
    Input('upload-intervals', 'contents'),
    State('upload-collars',   'filename'),
    State('upload-intervals', 'filename'),
    prevent_initial_call=True,
)

def render_mapping_card(col_up, int_up, col_fn, int_fn):
    """Read headers only; nothing is committed to the stores until Apply."""
    blocks, errors = [], []

    for table, contents, fn, title in (
        ('collars',   col_up, col_fn, 'Collars'),
        ('intervals', int_up, int_fn, 'Lithology'),
    ):
        if not contents:
            continue
        try:
            raw = parse_upload(contents, fn)
        except Exception as exc:
            errors.append(f'{title}: could not read {fn} — {exc}')
            continue
        cols = list(raw.columns)
        blocks.append(card([
            h4(f'{title} — {fn}  ({len(raw):,} rows)'),
            _map_row(table, FIELD_SETS[table], cols),
        ]))

    if errors:
        blocks.append(html.Div(['✗ ' + e for e in errors],
                               style={'color': '#f16d6d', 'fontFamily': MONO,
                                      'fontSize': '0.78rem'}))
    if not blocks:
        return None

    blocks.append(html.Div([
        btn('Apply Mapping & Load', 'btn-apply-colmap',
            colour=GREEN, bg='#1a3d2b', border='#2e6b40'),
        html.Span('  * required', style={'color': DIM, 'fontFamily': MONO,
                                         'fontSize': '0.75rem', 'marginLeft': '12px'}),
    ], style={'marginBottom': '12px'}))
    return blocks

@app.callback(
    Output('store-collars',   'data'),
    Output('store-intervals', 'data'),
    Output('store-formations','data'),
    Output('store-model-extent', 'data'),
    Output('load-status',     'children'),
    Output('store-load-token', 'data'),          # ← 6 outputs
    Input('btn-sample',       'n_clicks'),
    Input('btn-apply-colmap', 'n_clicks'),
    State('upload-collars',   'contents'),
    State('upload-intervals', 'contents'),
    State('upload-collars',   'filename'),
    State('upload-intervals', 'filename'),
    State({'type': 'colmap', 'table': ALL, 'field': ALL}, 'value'),
    State({'type': 'colmap', 'table': ALL, 'field': ALL}, 'id'),
    State('store-collars',    'data'),
    State('store-intervals',  'data'),
    State('store-load-token', 'data'),           # ← this is the missing one
    prevent_initial_call=True,
)

def load_data(n_sample, n_apply, col_up, int_up, col_fn, int_fn,
              map_vals, map_ids, cur_col, cur_ivl, cur_token):
    ctx = callback_context.triggered_id

    if ctx == 'btn-sample':
        col, ivl = load_sample()
        warn = []
    elif ctx == 'btn-apply-colmap':
        # Rebuild {table: {canonical: source_column}} from the pattern-matched dropdowns
        mappings = {'collars': {}, 'intervals': {}}
        for val, id_ in zip(map_vals or [], map_ids or []):
            if val:
                mappings[id_['table']][id_['field']] = val
        try:
            if col_up:
                col = apply_column_map(parse_upload(col_up, col_fn),
                                       mappings['collars'], COLLAR_FIELDS, 'Collars')
            else:
                col = pd.read_json(io.StringIO(cur_col), orient='split') if cur_col else pd.DataFrame()

            if int_up:
                ivl = apply_column_map(parse_upload(int_up, int_fn),
                                       mappings['intervals'], INTERVAL_FIELDS, 'Lithology')
            else:
                ivl = pd.read_json(io.StringIO(cur_ivl), orient='split') if cur_ivl else pd.DataFrame()
        except ValueError as exc:
            return (no_update, no_update, no_update, no_update,
                    html.Span(f'✗ {exc}', style={'color': '#f16d6d'}),
                    no_update)

        warn = validate_loaded(col, ivl) if not col.empty and not ivl.empty else []
    else:
        return (no_update, no_update, no_update,
                no_update, no_update, no_update)

    if not ivl.empty:
        if 'Formation' not in ivl.columns:
            ivl['Formation'] = ''
        ivl['Formation'] = ivl['Formation'].fillna('')

    formations = default_formations_config(ivl) if not ivl.empty else []
    extent = compute_model_extent(col, ivl) if not col.empty and not ivl.empty else []

    status = [html.Span(f'✓ Loaded — {len(col)} holes, {len(ivl)} intervals')]
    for w in warn:
        status.append(html.Div(f'⚠ {w}', style={'color': '#e0b050'}))

    return (col.to_json(orient='split'),
            ivl.to_json(orient='split'),
            json.dumps(formations),
            json.dumps(extent),
            status,
            (cur_token or 0) + 1)


# ---------------------------------------------------------------------------
# Tab router
# ---------------------------------------------------------------------------

@app.callback(
    Output('tab-content', 'children'),
    Input('tabs', 'value'),
    Input('store-load-token', 'data'),
    State('store-collars',   'data'),
    State('store-intervals', 'data'),
    State('store-formations','data'),
)
def render_tab(tab, _token, col, ivl, form):
    if tab == 'tab-collars':    return render_collars(col)
    if tab == 'tab-intervals':  return render_intervals(ivl)
    if tab == 'tab-formations': return render_formations(form, ivl)
    if tab == 'tab-3d':         return render_3d(col, ivl, form)
    return html.Div()


# ---------------------------------------------------------------------------
# COLLARS TAB
# ---------------------------------------------------------------------------

def render_collars(col_data):
    if not col_data:
        return html.Div('No data loaded.', style={'color': DIM, 'fontFamily': MONO,
                                                   'padding': '20px'})
    df = read_store(col_data)

    fig = go.Figure(go.Scatter(
        x=df['Easting'], y=df['Northing'], mode='markers+text',
        text=df['HoleID'], textposition='top center',
        marker=dict(size=10, color=BLUE, line=dict(width=1, color=BG3)),
        hovertemplate='<b>%{text}</b><br>E: %{x}<br>N: %{y}<extra></extra>',
    ))
    fig.update_layout(
        plot_bgcolor=BG, paper_bgcolor=BG,
        font=dict(color=TEXT, family=MONO, size=11),
        xaxis=dict(title='Easting (m)',  gridcolor='#1e2840', zerolinecolor=BORDER),
        yaxis=dict(title='Northing (m)', gridcolor='#1e2840', zerolinecolor=BORDER,
                   scaleanchor='x'),
        margin=dict(l=60, r=20, t=30, b=50), height=360,
    )

    return html.Div([
        h4('Collar Locations'),
        dcc.Graph(figure=fig, style={'marginBottom': '20px'}),
        dash_table.DataTable(
            id='table-collars',
            data=df.to_dict('records'),
            columns=[{'name': c, 'id': c, 'editable': c != 'HoleID'} for c in df.columns],
            editable=True,
            **TABLE_STYLE,
        ),
    ])


# ---------------------------------------------------------------------------
# INTERVALS TAB
# ---------------------------------------------------------------------------

def render_intervals(int_data):
    if not int_data:
        return html.Div('No interval data loaded.', style={'color': DIM,
                                                           'fontFamily': MONO, 'padding': '20px'})
    df = read_store(int_data)
    if 'Formation' not in df.columns:
        df['Formation'] = ''
    df['Formation'] = df['Formation'].fillna('')

    unique_lith = sorted(df['Lithology'].unique()) if 'Lithology' in df.columns else []

    return html.Div([
        # Bulk mapping panel
        card([
            h4('Bulk String → Formation Mapping'),
            html.Div([
                label('Number of formations'),
                inp('n-formations', val=4, type='number', min=1, max=12, width='80px'),
                html.Span(style={'marginLeft': '10px'}),
                btn('Generate Fields', 'btn-gen-fields'),
            ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '14px'}),
            html.Div(id='mapping-fields'),
            card([
                label('Unique lithology strings in data:'),
                html.Ul(
                    [html.Li(l, style={'color': TEXT, 'fontSize': '0.8rem', 'fontFamily': MONO})
                     for l in unique_lith],
                    style={'margin': 0, 'paddingLeft': '18px', 'maxHeight': '180px',
                           'overflowY': 'auto'},
                ),
            ]),
            btn('Apply Mapping to Intervals', 'btn-apply-mapping',
                colour=GREEN, bg='#1a3d2b', border='#2e6b40'),
        ]),

        # Interval table
        h4('Interval Table — Formation column is editable'),
        html.Div([
            label('Filter by hole:'),
            dcc.Dropdown(
                id='hole-filter',
                options=[{'label': 'All holes', 'value': '__all__'}] +
                        [{'label': h, 'value': h} for h in sorted(df['HoleID'].unique())],
                value='__all__', clearable=False,
                style={'background': BG2, 'color': TEXT, 'border': f'1px solid {BORDER}',
                       'fontFamily': MONO, 'fontSize': '0.82rem',
                       'width': '200px', 'marginLeft': '10px'},
            ),
        ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '10px'}),

        dash_table.DataTable(
            id='table-intervals',
            data=df.to_dict('records'),
            columns=[{'name': c, 'id': c, 'editable': c == 'Formation'}
                     for c in df.columns],
            sort_action='native',
            page_size=25,
            style_table=TABLE_STYLE['style_table'],
            style_header=TABLE_STYLE['style_header'],
            style_cell=TABLE_STYLE['style_cell'],
            style_data_conditional=TABLE_STYLE['style_data_conditional'] + [
                {'if': {'column_id': 'Formation'},
                 'backgroundColor': '#101e30', 'color': BLUE},
            ],
        ),

        dcc.Store(id='store-intervals-local', data=int_data),
    ])


@app.callback(
    Output('mapping-fields', 'children'),
    Input('btn-gen-fields', 'n_clicks'),
    State('n-formations', 'value'),
    prevent_initial_call=True,
)
def gen_fields(_, n):
    n = int(n or 4)
    defaults = [
        ('Upper Till',  'brown silty clay till, grey clay till, silty till'),
        ('Sand Lens',   'fine to medium sand, medium sand, fine sand with silt, sand and gravel'),
        ('Lower Till',  'grey sandy till, dense clay till, grey till with cobbles'),
        ('Basal Sand',  'coarse sand, medium to coarse sand, sand with gravel stringers'),
        ('Gravel Lens', 'sandy gravel, gravel with sand, coarse gravel'),
    ]
    rows = []
    for i in range(n):
        dn, dk = defaults[i] if i < len(defaults) else ('', '')
        rows.append(html.Div([
            dcc.Input(id={'type': 'form-name', 'index': i}, value=dn,
                      placeholder=f'Formation {i+1}',
                      style={'background': BG, 'color': TEXT, 'border': f'1px solid {BORDER}',
                             'borderRadius': '4px', 'padding': '6px 10px', 'fontFamily': MONO,
                             'fontSize': '0.82rem', 'width': '160px', 'marginRight': '10px'}),
            dcc.Input(id={'type': 'form-keywords', 'index': i}, value=dk,
                      placeholder='comma-separated keywords',
                      style={'background': BG, 'color': TEXT, 'border': f'1px solid {BORDER}',
                             'borderRadius': '4px', 'padding': '6px 10px', 'fontFamily': MONO,
                             'fontSize': '0.82rem', 'flex': 1}),
        ], style={'display': 'flex', 'marginBottom': '8px'}))
    return rows


@app.callback(
    Output('table-intervals', 'data'),
    Output('store-intervals',  'data', allow_duplicate=True),
    Input('btn-apply-mapping', 'n_clicks'),
    Input('hole-filter', 'value'),
    State('store-intervals-local', 'data'),
    State('table-intervals', 'data'),
    State({'type': 'form-name',     'index': ALL}, 'value'),
    State({'type': 'form-keywords', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def apply_mapping_or_filter(_, hole, stored, table, names, keywords):
    ctx = callback_context.triggered_id

    if table:
        df = pd.DataFrame(table)
    elif stored:
        df = read_store(stored)
        if 'Formation' not in df.columns:
            df['Formation'] = ''
    else:
        return no_update, no_update
    df['Formation'] = df['Formation'].fillna('')

    if ctx == 'btn-apply-mapping':
        for name, kw_str in zip(names, keywords):
            if not name or not kw_str:
                continue
            kws = [k.strip().lower() for k in kw_str.split(',') if k.strip()]
            mask = df['Lithology'].str.lower().apply(
                lambda s: any(k in s for k in kws))
            df.loc[mask, 'Formation'] = name

    display = df[df['HoleID'] == hole] if hole and hole != '__all__' else df
    return display.to_dict('records'), df.to_json(orient='split')


@app.callback(
    Output('store-intervals', 'data', allow_duplicate=True),
    Input('table-intervals', 'data'),
    State('store-intervals', 'data'),
    State('hole-filter', 'value'),
    prevent_initial_call=True,
)
def sync_edits(table, stored, hole):
    if not table or not stored:
        return no_update
    full = read_store(stored)
    full['Formation'] = full['Formation'].fillna('')
    edited = pd.DataFrame(table)
    if hole and hole != '__all__':
        mask = full['HoleID'] == hole
        full.loc[mask, 'Formation'] = edited['Formation'].values
    else:
        full['Formation'] = edited['Formation'].values
    return full.to_json(orient='split')


@app.callback(
    Output('store-formations', 'data', allow_duplicate=True),
    Input('store-intervals', 'data'),
    State('store-formations', 'data'),
    prevent_initial_call=True,
)
def rebuild_formations(ivl_data, form_data):
    if not ivl_data:
        return no_update
    ivl= read_store(ivl_data)
    if 'Formation' not in ivl.columns:
        return no_update
    new_names = {f for f in ivl['Formation'].unique() if f}
    if not new_names:
        return no_update

    existing = json.loads(form_data) if form_data else []
    existing_names = {f['name'] for f in existing}
    used = len(existing)
    for name in sorted(new_names - existing_names):
        is_lens = any(kw in name.lower() for kw in ('sand', 'lens', 'gravel'))
        existing.append({
            'name':     name,
            'colour':   DEFAULT_COLOURS[used % len(DEFAULT_COLOURS)],
            'type':     'Lens' if is_lens else 'GemPy',
            'relation': 'ERODE',
            'enabled':  True,
            'order':    used,
        })
        used += 1
    return json.dumps(existing)


# ---------------------------------------------------------------------------
# FORMATIONS TAB
# ---------------------------------------------------------------------------

def render_formations(form_data, int_data):
    if not form_data:
        return html.Div('Load interval data and apply a mapping first.',
                        style={'color': DIM, 'fontFamily': MONO, 'padding': '20px'})
    formations = json.loads(form_data)

    rows = []
    for i, f in enumerate(formations):
        rows.append(html.Div([
            # Age order number input — 1 = youngest
            dcc.Input(
                id={'type': 'form-order', 'index': i},
                type='number', value=f.get('order', i + 1),
                min=1, max=len(formations),
                style={'background': BG, 'color': BLUE, 'border': f'1px solid {BORDER}',
                       'borderRadius': '4px', 'padding': '4px 6px', 'fontFamily': MONO,
                       'fontSize': '0.85rem', 'width': '48px', 'marginRight': '12px',
                       'textAlign': 'center'},
            ),
            # Colour swatch
            html.Div(style={'width': '16px', 'height': '16px', 'borderRadius': '3px',
                            'background': f['colour'], 'marginRight': '12px',
                            'flexShrink': 0}),
            # Name
            html.Span(f['name'], style={'fontFamily': MONO, 'fontSize': '0.88rem',
                                        'color': TEXT, 'width': '160px', 'flexShrink': 0}),
            # Type
            dcc.RadioItems(
                id={'type': 'form-type', 'index': i},
                options=[{'label': ' GemPy', 'value': 'GemPy'},
                         {'label': ' Lens',  'value': 'Lens'}],
                value=f['type'], inline=True,
                style={'color': TEXT, 'fontFamily': MONO, 'fontSize': '0.82rem',
                       'width': '160px', 'flexShrink': 0},
            ),
            # Structural relation
            dcc.RadioItems(
                id={'type': 'form-relation', 'index': i},
                options=[{'label': ' Erode', 'value': 'ERODE'},
                         {'label': ' Onlap', 'value': 'ONLAP'},
                         {'label': ' Fault', 'value': 'FAULT'}],
                value=f.get('relation', 'ERODE'), inline=True,
                style={'color': TEXT, 'fontFamily': MONO, 'fontSize': '0.82rem',
                       'width': '240px', 'flexShrink': 0},
            ),
            # Enabled
            dcc.Checklist(
                id={'type': 'form-enabled', 'index': i},
                options=[{'label': ' Enabled', 'value': 'on'}],
                value=['on'] if f.get('enabled', True) else [],
                style={'color': TEXT, 'fontFamily': MONO, 'fontSize': '0.82rem'},
            ),
        ], style={
            'display': 'flex', 'alignItems': 'center',
            'padding': '8px 14px',
            'borderBottom': f'1px solid #1e2840',
            'background': BG2 if i % 2 == 0 else BG,
        }))

    col_hdr = lambda text, width=None: html.Span(
        text, style={
            'fontFamily': MONO, 'fontSize': '0.75rem', 'color': DIM,
            'letterSpacing': '0.06em',
            **({'width': width, 'display': 'inline-block'} if width else {}),
        }
    )

    return html.Div([
        h4('Formation Configuration'),
        html.P('Set Age (1 = youngest). Rows re-sort on change.',
               style={'color': DIM, 'fontFamily': MONO, 'fontSize': '0.78rem',
                      'marginTop': '-8px', 'marginBottom': '12px'}),

        html.Div([
            col_hdr('Age',       '60px'),
            col_hdr('',          '28px'),   # swatch
            col_hdr('Formation', '172px'),
            col_hdr('Type',      '160px'),
            col_hdr('Structural Relation', '240px'),
            col_hdr('Status'),
        ], style={'padding': '8px 14px', 'background': BG3,
                  'border': f'1px solid {BORDER}',
                  'borderRadius': '6px 6px 0 0'}),

        html.Div(rows, id='formations-list',
                 style={'border': f'1px solid {BORDER}', 'borderTop': 'none',
                        'borderRadius': '0 0 6px 6px', 'overflow': 'hidden',
                        'marginBottom': '16px'}),

        card([
            html.P('GemPy formations → top-contact surface points fed to RBF interpolation '
                   'with horizontal orientations.',
                   style={'margin': '0 0 4px', 'fontSize': '0.78rem', 'color': DIM,
                          'fontFamily': MONO}),
            html.P('Lens formations → injected as ellipsoidal bodies post-compute.',
                   style={'margin': '0 0 4px', 'fontSize': '0.78rem', 'color': DIM,
                          'fontFamily': MONO}),
            html.P('Age order feeds GemPy stacking index — 1 (youngest) erodes into 2, etc.',
                   style={'margin': 0, 'fontSize': '0.78rem', 'color': DIM,
                          'fontFamily': MONO}),
        ]),
    ])


@app.callback(
    Output('store-formations', 'data', allow_duplicate=True),
    Input({'type': 'form-order',    'index': ALL}, 'value'),
    Input({'type': 'form-type',     'index': ALL}, 'value'),
    Input({'type': 'form-relation', 'index': ALL}, 'value'),
    Input({'type': 'form-enabled',  'index': ALL}, 'value'),
    State('store-formations', 'data'),
    prevent_initial_call=True,
)
def update_formation_props(orders, types, relations, enableds, form_data):
    if not form_data:
        return no_update
    formations = json.loads(form_data)

    # Update all properties from current UI state
    for i, f in enumerate(formations):
        if i < len(types):
            f['type']     = types[i]
        if i < len(relations):
            f['relation'] = relations[i]
        if i < len(enableds):
            f['enabled']  = bool(enableds[i])
        if i < len(orders) and orders[i] is not None:
            f['order'] = int(orders[i])

    # Re-sort by the user-specified order value, stable sort preserves
    # original position when two rows share the same number
    formations = sorted(formations, key=lambda f: f.get('order', 999))

    # Renumber sequentially so order values stay clean after re-sort
    for i, f in enumerate(formations):
        f['order'] = i + 1

    return json.dumps(formations)


# ---------------------------------------------------------------------------
# 3D VIEW TAB
# ---------------------------------------------------------------------------

# Extended palette for lithology (up to 24 unique strings)
LITH_PALETTE = [
    '#6baed6','#74c476','#fd8d3c','#9e9ac8','#f768a1','#41b6c4',
    '#fe9929','#a1d99b','#bcbddc','#fc8d59','#78c679','#fb6a4a',
    '#807dba','#fdae6b','#2ca25f','#de2d26','#3182bd','#31a354',
    '#e6550d','#756bb1','#636363','#bdbdbd','#d94801','#08519c',
]


def make_ellipsoid(cx, cy, cz, ax, ay, az, colour, name, n=24):
    u = np.linspace(0, 2*np.pi, n)
    v = np.linspace(0, np.pi,   n)
    x = (cx + ax * np.outer(np.cos(u), np.sin(v))).flatten()
    y = (cy + ay * np.outer(np.sin(u), np.sin(v))).flatten()
    z = (cz + az * np.outer(np.ones(n), np.cos(v))).flatten()
    return go.Mesh3d(x=x, y=y, z=z, alphahull=0, color=colour, opacity=0.35,
                     name=name, showlegend=True,
                     hovertemplate=f'{name}<br>({cx:.0f}, {cy:.0f}, {cz:.0f})<extra></extra>')


def build_lith_colour_map(intervals_df, lith_colours_store):
    """Return {lithology_string: hex_colour}, seeded from store if available."""
    unique = sorted(intervals_df['Lithology'].dropna().unique())
    stored = json.loads(lith_colours_store) if lith_colours_store else {}
    out = {}
    for i, lith in enumerate(unique):
        out[lith] = stored.get(lith, LITH_PALETTE[i % len(LITH_PALETTE)])
    return out


def build_3d_figure(collars, intervals, formations, colour_mode, colour_map,
                    borehole_width=6, vert_exag=1.0):
    """
    Build the Plotly 3D figure.
    colour_mode    : 'Formation' | 'Lithology'
    colour_map     : dict  name/lith → hex colour
    borehole_width : line width in px
    vert_exag      : vertical exaggeration — Z coordinates are multiplied by
                     this value so the effect is exact and display-independent
    """
    ve = float(vert_exag or 1.0)

    def sz(z):
        """Scale a z value or list by vert_exag."""
        if isinstance(z, (list, tuple)):
            return [v * ve for v in z]
        return z * ve

    form_map   = {f['name']: f for f in formations}
    enabled    = {f['name'] for f in formations if f.get('enabled', True)}
    lens_set   = {f['name'] for f in formations if f['type'] == 'Lens'}
    intervals  = intervals.copy()
    intervals['Formation'] = intervals['Formation'].fillna('')

    traces = []

    for _, collar in collars.iterrows():
        hid, ex, ny_, el = (collar['HoleID'], collar['Easting'],
                            collar['Northing'], collar['Elevation'])
        traces.append(go.Scatter3d(
            x=[ex], y=[ny_], z=sz([el]),
            mode='markers+text',
            text=[hid], textposition='top center',
            marker=dict(size=5, color='#ffffff'),
            name=hid, showlegend=False,
            hovertemplate=f'<b>{hid}</b><br>E:{ex} N:{ny_} Elev:{el:.1f}<extra></extra>',
        ))
        for _, row in intervals[intervals['HoleID'] == hid].iterrows():
            fm   = row.get('Formation', '')
            lith = row.get('Lithology', '')

            if colour_mode == 'Formation' and fm and fm not in enabled:
                continue

            if colour_mode == 'Formation':
                colour   = colour_map.get(fm, DIM) if fm else DIM
                leg_name = fm or 'Unmapped'
            else:
                colour   = colour_map.get(lith, DIM) if lith else DIM
                leg_name = lith or 'Unknown'

            z_top = el - row['From']
            z_bot = el - row['To']
            traces.append(go.Scatter3d(
                x=[ex, ex], y=[ny_, ny_],
                z=sz([z_top, z_bot]),
                mode='lines', line=dict(color=colour, width=borehole_width),
                name=leg_name, showlegend=False,
                hovertemplate=(f'<b>{hid}</b><br>{lith}<br>'
                               f'Formation: {fm or "—"}<br>'
                               f'{row["From"]:.1f}–{row["To"]:.1f} m<extra></extra>'),
            ))

    # Legend dummy traces
    seen = set()
    for key, colour in colour_map.items():
        if key in seen:
            continue
        seen.add(key)
        if colour_mode == 'Formation':
            f = form_map.get(key)
            if f and not f.get('enabled', True):
                continue
        traces.append(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='lines',
            line=dict(color=colour, width=borehole_width),
            name=key, showlegend=True,
        ))

    # Lens ellipsoids — scale cz and az by vert_exag
    if colour_mode == 'Formation':
        for f in formations:
            if not f.get('enabled', True) or f['name'] not in lens_set:
                continue
            li = intervals[intervals['Formation'] == f['name']]
            if li.empty:
                continue
            merged = li.merge(collars, on='HoleID')
            mid_z  = merged['Elevation'] - (merged['From'] + merged['To']) / 2
            cx  = merged['Easting'].mean()
            cy  = merged['Northing'].mean()
            cz  = mid_z.mean()
            ax_ = max(merged['Easting'].std()  * 1.5, 20)
            ay_ = max(merged['Northing'].std() * 1.5, 20)
            az_ = max(((merged['To'] - merged['From']) / 2).mean(), 2)
            traces.append(make_ellipsoid(cx, cy, cz * ve, ax_, ay_, az_ * ve,
                                         f['colour'], f['name'] + ' (lens)'))

    # Z-axis tick labels show true elevation (divide scaled ticks by ve)
    # Plotly doesn't support custom tick formatters easily, so we annotate
    # the axis title to indicate exaggeration
    z_title = 'Elevation (m)' if ve == 1.0 else f'Elevation (m)  ×{ve:.1f} VE'

    fig = go.Figure(data=traces)
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='Easting (m)',  backgroundcolor=BG,
                       gridcolor='#1e2840',  zerolinecolor=BORDER),
            yaxis=dict(title='Northing (m)', backgroundcolor=BG,
                       gridcolor='#1e2840',  zerolinecolor=BORDER),
            zaxis=dict(title=z_title,        backgroundcolor=BG,
                       gridcolor='#1e2840',  zerolinecolor=BORDER),
            bgcolor=BG,
            aspectmode='cube',
        ),
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color=TEXT, family=MONO, size=11),
        legend=dict(bgcolor=BG2, bordercolor=BORDER, borderwidth=1,
                    font=dict(size=11, family=MONO)),
        margin=dict(l=0, r=0, t=30, b=0), height=560,
    )
    return fig


def render_3d(col_data, int_data, form_data):
    if not col_data or not int_data:
        return html.Div('Load collars and intervals first.',
                        style={'color': DIM, 'fontFamily': MONO, 'padding': '20px'})

    intervals = read_store(int_data)
    intervals['Formation'] = intervals['Formation'].fillna('')
    if not (intervals['Formation'].astype(str).str.strip() != '').any():
        return html.Div('Apply the string → formation mapping on the Intervals tab first.',
                        style={'color': DIM, 'fontFamily': MONO, 'padding': '20px'})

    collars    = read_store(col_data)
    formations = json.loads(form_data) if form_data else []
    colour_map = {f['name']: f['colour'] for f in formations}
    fig = build_3d_figure(collars, intervals, formations, 'Formation', colour_map,
                          borehole_width=6, vert_exag=1.0)

    return html.Div([
        h4('3D Borehole View'),
        dcc.Graph(id='graph-3d', figure=fig, 
                  style={'height': '560px', 'marginBottom': '20px'}),

        # Display + symbology panel
        card([
            h4('Display'),
            html.Div([
                html.Div([
                    label('Colour by:'),
                    dcc.RadioItems(
                        id='colour-mode',
                        options=[{'label': ' Formation', 'value': 'Formation'},
                                 {'label': ' Lithology', 'value': 'Lithology'}],
                        value='Formation', inline=True,
                        style={'color': TEXT, 'fontFamily': MONO, 'fontSize': '0.85rem',
                               'marginLeft': '12px'},
                    ),
                ], style={'display': 'flex', 'alignItems': 'center'}),

                html.Div(style={'width': '1px', 'background': BORDER,
                                'margin': '0 24px', 'alignSelf': 'stretch'}),

                html.Div([
                    label('Borehole width (px)'),
                    inp('borehole-width', val=6, type='number', min=1, max=20, width='65px'),
                ], style={'marginRight': '20px'}),

                html.Div([
                    label('Vertical exaggeration'),
                    inp('vert-exag', val=1, type='number', min=0.1, max=20,
                        step=0.5, width='65px'),
                ]),
            ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '16px',
                      'flexWrap': 'wrap', 'gap': '8px'}),

            html.Div(_symbology_table(colour_map), id='symbology-table'),
        ]),

        # GemPy run panel
        card([
            h4('Run GemPy Model'),
            html.Div([
                html.Div([
                    label('Resolution (nx, ny, nz)'),
                    html.Div([
                        inp('res-nx', val=50, type='number', min=10, max=200, width='70px'),
                        html.Span('×', style={'color': DIM, 'margin': '0 6px',
                                              'fontFamily': MONO}),
                        inp('res-ny', val=50, type='number', min=10, max=200, width='70px'),
                        html.Span('×', style={'color': DIM, 'margin': '0 6px',
                                              'fontFamily': MONO}),
                        inp('res-nz', val=50, type='number', min=10, max=200, width='70px'),
                    ], style={'display': 'flex', 'alignItems': 'center'}),
                ], style={'marginRight': '24px'}),
                html.Div([
                    label('Refinement'),
                    inp('res-refine', val=1, type='number', min=1, max=4, width='60px'),
                ], style={'marginRight': '24px'}),
                html.Div([
                    label(' '),
                    btn('▶  Run GemPy', 'btn-run-gempy',
                        colour=GREEN, bg='#1a3d2b', border='#2e6b40'),
                ]),
            ], style={'display': 'flex', 'alignItems': 'flex-end'}),
            html.Div(id='model-status', style={
                'marginTop': '12px', 'fontFamily': MONO, 'fontSize': '0.82rem',
                'color': DIM, 'whiteSpace': 'pre-wrap', 'maxHeight': '120px',
                'overflowY': 'auto',
            }),
        ]),
    ])


# ---------------------------------------------------------------------------
# Symbology callbacks
# ---------------------------------------------------------------------------

def _colour_row(key, colour, index):
    """One row in the symbology table: swatch + name + hex input."""
    return html.Div([
        html.Div(id={'type': 'swatch', 'index': index},
                 style={'width': '18px', 'height': '18px', 'borderRadius': '3px',
                        'background': colour, 'flexShrink': 0, 'marginRight': '10px',
                        'border': f'1px solid {BORDER}'}),
        html.Span(key, style={'fontFamily': MONO, 'fontSize': '0.82rem',
                              'color': TEXT, 'flex': 1, 'marginRight': '12px',
                              'overflow': 'hidden', 'textOverflow': 'ellipsis',
                              'whiteSpace': 'nowrap'}),
        dcc.Input(
            id={'type': 'colour-input', 'index': index},
            value=colour,
            maxLength=7,
            style={'background': BG, 'color': TEXT, 'border': f'1px solid {BORDER}',
                   'borderRadius': '4px', 'padding': '4px 8px', 'fontFamily': MONO,
                   'fontSize': '0.82rem', 'width': '90px'},
        ),
    ], style={'display': 'flex', 'alignItems': 'center', 'padding': '6px 10px',
              'borderBottom': f'1px solid #1e2840',
              'background': BG2 if index % 2 == 0 else BG})


@app.callback(
    Output('symbology-table', 'children'),
    Output('graph-3d', 'figure'),
    Input('colour-mode', 'value'),
    Input({'type': 'colour-input', 'index': ALL}, 'value'),
    Input('borehole-width', 'value'),
    Input('vert-exag', 'value'),
    State('store-collars',      'data'),
    State('store-intervals',    'data'),
    State('store-formations',   'data'),
    State('store-lith-colours', 'data'),
    prevent_initial_call=True,
)

def _symbology_table(colour_map):
    rows = [_colour_row(k, v, i) for i, (k, v) in enumerate(colour_map.items())]
    return html.Div([
        html.Div([
            html.Span('Colour', style={'width': '30px', 'display': 'inline-block',
                                       'fontFamily': MONO, 'fontSize': '0.75rem',
                                       'color': DIM, 'marginRight': '10px'}),
            html.Span('Name', style={'flex': 1, 'fontFamily': MONO,
                                     'fontSize': '0.75rem', 'color': DIM}),
            html.Span('Hex', style={'width': '90px', 'fontFamily': MONO,
                                    'fontSize': '0.75rem', 'color': DIM}),
        ], style={'display': 'flex', 'padding': '6px 10px', 'background': BG3,
                  'border': f'1px solid {BORDER}', 'borderRadius': '4px 4px 0 0'}),
        html.Div(rows, style={'border': f'1px solid {BORDER}', 'borderTop': 'none',
                              'borderRadius': '0 0 4px 4px',
                              'maxHeight': '320px', 'overflowY': 'auto'}),
    ])

def update_symbology(colour_mode, colour_inputs, bh_width, v_exag,
                     col_data, int_data, form_data, lith_colours):
    if not col_data or not int_data:
        return html.Div('No data loaded.', style={'color': DIM, 'fontFamily': MONO}), go.Figure()

    collars   = read_store(col_data)
    intervals = read_store(int_data)
    intervals['Formation'] = intervals['Formation'].fillna('')
    formations = json.loads(form_data) if form_data else []

    ctx = callback_context.triggered[0]['prop_id']

    if colour_mode == 'Formation':
        # Build ordered key list matching formation order
        keys    = [f['name'] for f in formations]
        colours = [f['colour'] for f in formations]

        # If a colour input changed, update formations colours
        if 'colour-input' in ctx and colour_inputs:
            for i, f in enumerate(formations):
                if i < len(colour_inputs) and colour_inputs[i]:
                    val = colour_inputs[i].strip()
                    if val.startswith('#') and len(val) in (4, 7):
                        f['colour'] = val
            colours = [f['colour'] for f in formations]

        colour_map = dict(zip(keys, colours))

    else:  # Lithology
        stored_lith = json.loads(lith_colours) if lith_colours else {}
        unique_liths = sorted(intervals['Lithology'].dropna().unique())
        colour_map = {}
        for i, lith in enumerate(unique_liths):
            colour_map[lith] = stored_lith.get(lith, LITH_PALETTE[i % len(LITH_PALETTE)])

        # If a colour input changed, update lith colours
        if 'colour-input' in ctx and colour_inputs:
            for i, lith in enumerate(unique_liths):
                if i < len(colour_inputs) and colour_inputs[i]:
                    val = colour_inputs[i].strip()
                    if val.startswith('#') and len(val) in (4, 7):
                        colour_map[lith] = val

    # Build table rows
    rows = [_colour_row(k, v, i) for i, (k, v) in enumerate(colour_map.items())]
    table = html.Div([
        html.Div([
            html.Span('Colour', style={'width': '30px', 'display': 'inline-block',
                                       'fontFamily': MONO, 'fontSize': '0.75rem',
                                       'color': DIM, 'marginRight': '10px'}),
            html.Span('Name',   style={'flex': 1, 'fontFamily': MONO,
                                       'fontSize': '0.75rem', 'color': DIM}),
            html.Span('Hex',    style={'width': '90px', 'fontFamily': MONO,
                                       'fontSize': '0.75rem', 'color': DIM}),
        ], style={'display': 'flex', 'padding': '6px 10px', 'background': BG3,
                  'borderBottom': f'1px solid {BORDER}',
                  'border': f'1px solid {BORDER}',
                  'borderRadius': '4px 4px 0 0'}),
        html.Div(rows, style={'border': f'1px solid {BORDER}', 'borderTop': 'none',
                              'borderRadius': '0 0 4px 4px',
                              'maxHeight': '320px', 'overflowY': 'auto'}),
    ])

    fig = build_3d_figure(collars, intervals, formations, colour_mode, colour_map,
                          borehole_width=int(bh_width or 6),
                          vert_exag=float(v_exag or 1.0))
    return table, fig


# Persist lith colours back to store when changed
@app.callback(
    Output('store-lith-colours', 'data'),
    Output('store-formations',   'data', allow_duplicate=True),
    Input({'type': 'colour-input', 'index': ALL}, 'value'),
    State('colour-mode',        'value'),
    State('store-intervals',    'data'),
    State('store-formations',   'data'),
    State('store-lith-colours', 'data'),
    prevent_initial_call=True,
)
def persist_colours(colour_inputs, colour_mode, int_data, form_data, lith_data):
    if not colour_inputs:
        return no_update, no_update

    if colour_mode == 'Lithology':
        if not int_data:
            return no_update, no_update
        intervals = read_store(int_data)
        unique_liths = sorted(intervals['Lithology'].dropna().unique())
        stored = json.loads(lith_data) if lith_data else {}
        for i, lith in enumerate(unique_liths):
            if i < len(colour_inputs) and colour_inputs[i]:
                val = colour_inputs[i].strip()
                if val.startswith('#') and len(val) in (4, 7):
                    stored[lith] = val
        return json.dumps(stored), no_update

    else:  # Formation
        if not form_data:
            return no_update, no_update
        formations = json.loads(form_data)
        for i, f in enumerate(formations):
            if i < len(colour_inputs) and colour_inputs[i]:
                val = colour_inputs[i].strip()
                if val.startswith('#') and len(val) in (4, 7):
                    f['colour'] = val
        return no_update, json.dumps(formations)


# Initial graph render when tab first loads (no colour-input triggers yet)
@app.callback(
    Output('graph-3d',        'figure',   allow_duplicate=True),
    Output('symbology-table', 'children', allow_duplicate=True),
    Input('tabs', 'value'),
    State('store-collars',      'data'),
    State('store-intervals',    'data'),
    State('store-formations',   'data'),
    State('store-lith-colours', 'data'),
    prevent_initial_call=True,
)

# ---------------------------------------------------------------------------
# GemPy model run
# ---------------------------------------------------------------------------

def _run_model_thread(formations, surface_points_df, extent, resolution, refinement):
    from glacial_geomodel import GlacialGeoModel
    _model_state['running'] = True
    _model_state['status']  = 'running'
    _model_state['log']     = ['Starting GemPy model...']
    try:
        model = GlacialGeoModel(
            project_name='GeomodelGUI',
            extent=extent,
            resolution=resolution,
            refinement=refinement,
            formations=formations,
            surface_points_df=surface_points_df,
        )
        _model_state['log'].append('build()...')
        model.build()
        _model_state['log'].append('compute()...')
        model.compute()

        lens_formations = [f for f in formations
                           if f['type'] == 'Lens' and f.get('enabled', True)]
        for f in lens_formations:
            li = surface_points_df[surface_points_df['formation'] == f['name']]
            if li.empty:
                continue
            cx, cy, cz = li['X'].mean(), li['Y'].mean(), li['Z'].mean()
            ax_ = max(li['X'].std() * 1.5,  20)
            ay_ = max(li['Y'].std() * 1.5,  20)
            az_ = max(2.0, (li['Z'].max() - li['Z'].min()) / 2)
            model.add_lens(cx, cy, cz, ax_, ay_, az_, lens_name=f['name'])

        _model_state['model']  = model
        _model_state['status'] = 'done'
        _model_state['log'].append('✓ Model complete — launching PyVista window...')
        model.plot_3d(image=False)

    except Exception:
        _model_state['status'] = 'error'
        _model_state['log'].append(traceback.format_exc())
    finally:
        _model_state['running'] = False


@app.callback(
    Output('interval-poll', 'disabled'),
    Output('model-status',  'children', allow_duplicate=True),
    Input('btn-run-gempy', 'n_clicks'),
    State('store-collars',      'data'),
    State('store-intervals',    'data'),
    State('store-formations',   'data'),
    State('store-model-extent', 'data'),
    State('res-nx',    'value'),
    State('res-ny',    'value'),
    State('res-nz',    'value'),
    State('res-refine','value'),
    prevent_initial_call=True,
)
def start_model_run(n, col_data, int_data, form_data, extent_data,
                    nx, ny, nz, refine):
    if not n or _model_state['running']:
        return no_update, no_update
    if not col_data or not int_data or not form_data:
        return True, '✗ Load collars and intervals first.'

    collars   = read_store(col_data)
    intervals = read_store(int_data)
    formations = json.loads(form_data)
    extent     = json.loads(extent_data) if extent_data else compute_model_extent(collars, intervals)
    resolution = [int(nx or 50), int(ny or 50), int(nz or 50)]
    refinement = int(refine or 1)
    sp_df      = surface_points_from_intervals(intervals, collars)

    threading.Thread(
        target=_run_model_thread,
        args=(formations, sp_df, extent, resolution, refinement),
        daemon=True,
    ).start()
    return False, 'Running GemPy model...'


@app.callback(
    Output('model-status',  'children', allow_duplicate=True),
    Output('interval-poll', 'disabled', allow_duplicate=True),
    Input('interval-poll', 'n_intervals'),
    prevent_initial_call=True,
)
def poll_model_status(_):
    log    = '\n'.join(_model_state['log'][-8:])
    status = _model_state['status']
    if status == 'running':
        return log + '\n⏳ running...', False
    return log, True


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    app.run(debug=True, port=8050)
