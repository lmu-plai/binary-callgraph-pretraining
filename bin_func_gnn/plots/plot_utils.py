"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import matplotlib as mpl

def update_mpl_params():
    # Update params to match sigconf style
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Linux Libertine O'],
        'mathtext.fontset': 'cm',
        'pdf.fonttype': 42,
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'lines.linewidth': 1.0,
        'lines.markersize': 4.0,
    })

def get_model_color(model_name):
    if 'avg' in model_name.lower():
        return 'orange'
    elif 'gcn' in model_name.lower():
        return 'red'
    elif 'gat' in model_name.lower():
        return 'green'
    else:
        return 'blue'

def get_model_marker(model_name):
    if 'avg' in model_name.lower():
        return '^'
    elif 'gcn' in model_name.lower():
        return 'D'
    elif 'gat' in model_name.lower():
        return 's'
    else:
        return 'o'
