"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

from ida_db import IdaDB

GROUP_RESULTS_DB_SCHEMAS = {
    'group_results_bcsd': """CREATE TABLE group_results_bcsd(
                             model VARCHAR NOT NULL,
                             stripped BOOLEAN NOT NULL,
                             dataset_split VARCHAR NOT NULL,
                             call_depth INT NOT NULL,
                             groups VARCHAR NOT NULL,
                             label VARCHAR,
                             is_namespace_label BOOLEAN,
                             is_name_mangled BOOLEAN,
                             func_similarity FLOAT,
                             compileopt VARCHAR,
                             nodes_bits INT,
                             instrs_bits INT,
                             is_likely_isomorphic BOOLEAN,
                             top_callee_similarity FLOAT,
                             n_funcs INT NOT NULL,
                             bcsd_recall FLOAT,
                             bcsd_mrr FLOAT
                             );""",
    'group_results_xfl': """CREATE TABLE group_results_xfl(
                            model VARCHAR NOT NULL,
                            stripped BOOLEAN NOT NULL,
                            dataset_split VARCHAR NOT NULL,
                            call_depth INT NOT NULL,
                            groups VARCHAR NOT NULL,
                            label VARCHAR,
                            is_namespace_label BOOLEAN,
                            is_name_mangled BOOLEAN,
                            func_similarity FLOAT,
                            compileopt VARCHAR,
                            nodes_bits INT,
                            instrs_bits INT,
                            is_likely_isomorphic BOOLEAN,
                            top_callee_similarity FLOAT,
                            n_funcs INT NOT NULL,
                            xfl_precision FLOAT,
                            xfl_recall FLOAT,
                            xfl_f1 FLOAT
                            );""",
    'group_results_cod': """CREATE TABLE group_results_cod(
                            model VARCHAR NOT NULL,
                            stripped BOOLEAN NOT NULL,
                            dataset_split VARCHAR NOT NULL,
                            call_depth INT NOT NULL,
                            groups VARCHAR NOT NULL,
                            label VARCHAR,
                            is_namespace_label BOOLEAN,
                            is_name_mangled BOOLEAN,
                            func_similarity FLOAT,
                            compileopt VARCHAR,
                            nodes_bits INT,
                            instrs_bits INT,
                            is_likely_isomorphic BOOLEAN,
                            top_callee_similarity FLOAT,
                            n_funcs INT NOT NULL,
                            cod_accuracy FLOAT,
                            cod_precision FLOAT,
                            cod_recall FLOAT,
                            cod_f1 FLOAT
                            );""",
}


class GroupResultsDB(IdaDB):
    def _initialize_group_results_db(self):
        for schema in GROUP_RESULTS_DB_SCHEMAS.values():
            self._update_db(schema)

    def insert_group_results(self, task, values):
        query = f'INSERT INTO group_results_{task} ({", ".join(values.keys())}) VALUES ({", ".join(["%s"] * len(values))})'
        self._update_db(query, tuple(values.values()))
