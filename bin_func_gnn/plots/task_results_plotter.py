"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse

import pandas as pd
import matplotlib.pyplot as plt

from plot_utils import update_mpl_params, get_model_color, get_model_marker

PLOT_FORMAT_OPTIONS = ['pdf', 'png']  # pgf currently not supported


class TaskResultsPlotter:
    def __init__(self, plot_format):
        self.plot_format = plot_format
        self.task_config = {
            'bcsd': {'filepath': '../results/results_bcsd.csv', 'metric': 'recall', 'label': 'BCSD Recall'},
            'xfl': {'filepath': '../results/results_xfl.csv', 'metric': 'micro_f1', 'label': r'XFL F$_1$ Score'},
            'cod': {'filepath': '../results/results_cod.csv', 'metric': 'f1', 'label': r'COD F$_1$ Score'},
        }
        update_mpl_params()

    def run(self):
        dfs = {}
        for task, config in self.task_config.items():
            input_df = pd.read_csv(config['filepath'])
            model_cols = input_df['db_field'].str.split('_', expand=True)
            model_cols.columns = ['backbone', 'model', 'call_depth']
            dfs[task] = pd.concat([model_cols, input_df[config['metric']].rename('score')], axis=1)

        fig, axes = plt.subplots(2, 3, figsize=(7.07, 5), dpi=300)  # full page width for acmart sigconf
        flattened_axes = axes.flatten()
        plot_order = [('bcsd', 'clap'), ('xfl', 'clap'), ('cod', 'clap'), ('bcsd', 'jtrans'), ('xfl', 'jtrans'), ('cod', 'jtrans')]
        for i, (task, backbone) in enumerate(plot_order):
            ax = flattened_axes[i]
            df = dfs[task][dfs[task]['backbone'] == backbone]
            baseline = df[df['model'].isnull()]['score'].iloc[0]
            ax.axhline(y=baseline, color=get_model_color('baseline'), linestyle='--', linewidth=1.5, label='Baseline')
            for model in ['avg', 'gcn', 'gat']:
                model_df = df[df['model'] == model]
                ax.plot(model_df['call_depth'].astype(int), model_df['score'], marker=get_model_marker(model), linestyle='-', label=model.upper(), color=get_model_color(model))
            ax.set_title(f'{task.upper()} ({"CLAP" if backbone == "clap" else "jTrans"})')
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)
            ax.set_xlabel('Call Depth')
            ax.set_ylim(0, 1)
            ax.set_ylabel(self.task_config[task]['label'])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0), ncols=4)
        plt.tight_layout(rect=(0, 0.05, 1, 1))

        filename = f'task_results.{self.plot_format}'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f'Plot saved to {filename}')
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plots all results on the BCSD, COD, and XFL tasks')
    parser.add_argument('--plot_format', type=str, choices=PLOT_FORMAT_OPTIONS, default='pdf')
    args = parser.parse_args()

    plotter = TaskResultsPlotter(
        plot_format=args.plot_format,
    )
    plotter.run()
