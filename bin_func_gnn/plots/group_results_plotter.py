"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import argparse

from ida_db import IdaDB
from plot_utils import update_mpl_params, get_model_color, get_model_marker

TASK_OPTIONS = ['bcsd', 'xfl', 'cod']
PLOT_FORMAT_OPTIONS = ['pdf', 'png']  # pgf currently not supported

CONFIGS = {
    'cod': {
        'metric_col': 'cod_f1',
        'contextual_models': ['gat_1', 'avg_5'],
    },
    'xfl': {
        'metric_col': 'xfl_f1',
        'contextual_models': ['gat_1', 'avg_1'],
    },
    'bcsd': {
        'metric_col': 'bcsd_recall',
        'contextual_models': ['gat_2', 'avg_1'],
    }
}


class GroupResultsPlotter:
    def __init__(self, task, group_by_col, split_by_col, min_n_funcs, call_depth, show_hist, plot_format):
        self.task = task
        self.call_depth = call_depth
        self.show_hist = show_hist
        self.plot_format = plot_format
        self.group_by_col = group_by_col
        self.split_by_col = split_by_col
        self.min_n_funcs = min_n_funcs
        self.metric_col = CONFIGS[task]['metric_col']
        self.contextual_models = CONFIGS[task]['contextual_models']
        self.filename_prefix = f'{task}_{group_by_col}'
        if self.split_by_col:
            self.filename_prefix += f'_by_{split_by_col}'
        if self.call_depth is not None:
            self.filename_prefix += f'_depth_{self.call_depth}'
        update_mpl_params()

    def build_query(self):
        select_clauses = ['min(n_funcs) as n_funcs', self.group_by_col]
        column_names = ['n_funcs', self.group_by_col]
        if self.split_by_col:
            select_clauses.append(self.split_by_col)
            column_names.append(self.split_by_col)

        models = ['clap', 'jtrans']
        for contextual_model in self.contextual_models:
            models.append(f'clap_{contextual_model}')
            models.append(f'jtrans_{contextual_model}')
        for model in sorted(models):
            model_col = f'{self.metric_col}_{model}'
            clause = f"avg(case when model = '{model}' then {self.metric_col} end) as {model_col}"
            select_clauses.append(clause)
            column_names.append(model_col)

        selected_group = (f'{self.split_by_col},' if self.split_by_col else '') + self.group_by_col
        call_depth_clause = f'AND call_depth = {self.call_depth}' if self.call_depth is not None else ''
        query = f"""
            SELECT {', '.join(select_clauses)}
            FROM group_results_{self.task}
            WHERE groups = '{selected_group}'
            {call_depth_clause}
            GROUP BY {selected_group}
            HAVING min(n_funcs) >= {self.min_n_funcs}
            ORDER BY {self.group_by_col} ASC;
        """
        return query, column_names

    def plot_model_comparison(self, df):
        baseline_models = ['clap', 'jtrans']
        for baseline_model in baseline_models:
            column_width = 3.25  # approximate column width for acmart sigconf
            if self.split_by_col:
                column_width = 7.145  # full page width for acmart sigconf
            height = column_width * 3 / 4
            fig, ax1 = plt.subplots(figsize=(column_width, height), dpi=300)
            family_cols = [col for col in df.columns if baseline_model in col]
            if self.split_by_col:
                df_split = df[df[self.split_by_col].astype(bool)]
                df_other = df[~df[self.split_by_col].astype(bool)]
                for col in sorted(family_cols):
                    color = get_model_color(col)
                    marker = get_model_marker(col)
                    base_label = get_model_label(col)
                    split_label = 'namespace' if self.split_by_col == 'is_namespace_label' else 'C++'
                    other_label = 'other' if self.split_by_col == 'is_namespace_label' else 'C'
                    ax1.plot(df_split[self.group_by_col], df_split[col], marker=marker, linestyle='-', color=color, label=f'{base_label} ({split_label})')
                    ax1.plot(df_other[self.group_by_col], df_other[col], marker='x', linestyle='--', color=color, label=f'{base_label} ({other_label})')
            else:
                for col in sorted(family_cols):
                    color = get_model_color(col)
                    marker = get_model_marker(col)
                    label = get_model_label(col)
                    ax1.plot(df[self.group_by_col], df[col], marker=marker, linestyle='-', color=color, label=label)

            x_label_dict = {
                'is_namespace_label': 'Is Namespace Label',
                'label': 'Label',
                'is_name_mangled': 'Is Name Mangled',
                'func_similarity': 'Function Similarity (Rounded)',
                'compileopt': 'Compiler Optimization Level',
                'nodes_bits': r'$\lfloor\log_2(\mathrm{Nodes})\rfloor+1$',
                'instrs_bits': r'$\lfloor\log_2(\mathrm{Instructions})\rfloor+1$',
                'is_likely_isomorphic': 'Is Likely Isomorphic',
                'top_callee_similarity': 'Highest Callee Similarity (Rounded)',
            }
            y_label_dict = {
                'cod_f1': 'COD F1 Score',
                'xfl_f1': 'XFL F1 Score',
                'bcsd_recall': 'BCSD Recall',
            }
            x_label = x_label_dict[self.group_by_col]
            y_label = y_label_dict[self.metric_col]
            ax1.set_xlabel(x_label)
            ax1.set_ylabel(y_label)
            ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
            ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.125 if self.split_by_col else -0.3), ncols=3)
            ax1.set_ylim(0, 1)

            if pd.api.types.is_numeric_dtype(df[self.group_by_col]):
                ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
            else:
                plt.xticks(rotation=0, ha='center')

            if self.show_hist:
                ax2 = ax1.twinx()
                alpha = 0.3
                x_vals = sorted(df[self.group_by_col].unique())
                min_dx = min([x2 - x1 for x1, x2 in zip(x_vals[:-1], x_vals[1:])]) if isinstance(x_vals[0], (int, float)) else 1
                bar_width = 0.3 * min_dx
                if self.split_by_col:
                    hist_df_split = df[df[self.split_by_col].astype(bool)]#[[self.group_by_col, 'n_funcs']]
                    hist_df_other = df[~df[self.split_by_col].astype(bool)]#[[self.group_by_col, 'n_funcs']]
                    split_label = 'Namespace' if self.split_by_col == 'is_namespace_label' else 'C++'
                    other_label = 'Other' if self.split_by_col == 'is_namespace_label' else 'C'
                    ax2.bar(hist_df_split[self.group_by_col] - bar_width / 2, hist_df_split['n_funcs'], alpha=alpha, color='gray', width=bar_width, label=split_label, hatch=None)
                    ax2.bar(hist_df_other[self.group_by_col] + bar_width / 2, hist_df_other['n_funcs'], alpha=alpha, color='dimgray', width=bar_width, label=other_label, hatch='/////', edgecolor='white')
                    ax2.legend(loc='lower left')
                else:
                    ax2.bar(df[self.group_by_col], df['n_funcs'], alpha=alpha, color='gray', width=bar_width)
                ax2.set_ylabel('Number of Functions', color='gray')
                ax2.tick_params(axis='y', labelcolor='gray')
                ax2.set_yscale('log')
                ax2.set_ylim(1e2, 1e6)

            plt.tight_layout()
            plt.subplots_adjust(bottom=0.3)
            filename = f'{self.filename_prefix}_{baseline_model}.{self.plot_format}'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f'Plot saved to {filename}')
            plt.close()

    def run(self):
        sql_query, column_names = self.build_query()

        db = IdaDB()
        results_data = db._get_query_results(sql_query)
        results_df = pd.DataFrame(results_data, columns=column_names)

        csv_filename = f'{self.filename_prefix}.csv'
        results_df.to_csv(csv_filename, index=False)
        print(f'CSV exported to {csv_filename}')
        self.plot_model_comparison(results_df)


def get_model_label(col_name):
    parts = col_name.split('_')[2:]  # remove metric prefix
    model_name = 'jTrans' if parts[0] == 'jtrans' else 'CLAP' if parts[0] == 'clap' else None
    if len(parts) == 1:
        return f'{model_name} Baseline'
    return f'{parts[1].upper()}({parts[2]})'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plots results grouped by a specified dimension')
    parser.add_argument('--task', choices=TASK_OPTIONS, required=True)
    parser.add_argument('--group_by_col', type=str, required=True)
    parser.add_argument('--split_by_col', type=str, choices=['is_namespace_label', 'is_name_mangled'])
    parser.add_argument('--min_n_funcs', type=int, default=200)
    parser.add_argument('--call_depth', type=int)
    parser.add_argument('--show_hist', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--plot_format', type=str, choices=PLOT_FORMAT_OPTIONS, default='pdf')
    args = parser.parse_args()

    plotter = GroupResultsPlotter(
        task=args.task,
        group_by_col=args.group_by_col,
        split_by_col=args.split_by_col,
        min_n_funcs=args.min_n_funcs,
        call_depth=args.call_depth,
        show_hist=args.show_hist,
        plot_format=args.plot_format,
    )
    plotter.run()
