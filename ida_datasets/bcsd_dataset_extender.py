"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import pickle

import networkx as nx
import torch

from ida_db import IdaDB

MODE_OPTIONS = ['compileopt', 'func_similarity', 'subgraph']


class BscdDatasetExtender:
    def __init__(self, start_id: int, end_id: int, call_depth: int, stripped: bool, mode: str):
        self.start_id = start_id
        self.end_id = end_id
        self.call_depth = call_depth
        self.stripped = stripped
        self.mode = mode
        self.db = IdaDB(stripped=stripped)
        if self.mode == 'subgraph':
            self.field_prefix = f'subgraph{self.call_depth}_'
        elif self.mode in MODE_OPTIONS:
            self.field_prefix = ''
        else:
            raise ValueError(f'{mode=} not in {MODE_OPTIONS}')

    def run(self):
        self.ensure_fields_exist()
        for pair_id in range(self.start_id, self.end_id):
            print(f'Processing {pair_id=}')
            func_id_first, func_id_second = self.db.get_bcsd_pair(pair_id, ['func_id_first', 'func_id_second'])
            if self.mode == 'compileopt':
                query = f"""SELECT f.func_id, b.compileopt
                            FROM binary_functions f JOIN binaries b ON f.binary_id = b.binary_id
                            WHERE f.func_id = {func_id_first} OR f.func_id = {func_id_second}"""
                results = self.db._get_query_results(query)
                pair_fields = {
                    'compileopt_first': results[0][1] if results[0][0] == func_id_first else results[1][1],
                    'compileopt_second': results[0][1] if results[0][0] == func_id_second else results[1][1],
                }
            elif self.mode == 'func_similarity':
                pair_fields = {
                    'func_similarity_clap': self.compute_func_similarity(func_id_first, func_id_second, 'clap'),
                    'func_similarity_jtrans': self.compute_func_similarity(func_id_first, func_id_second, 'jtrans'),
                    'func_similarity_random': self.compute_func_similarity(func_id_first, func_id_second, 'random'),
                }
            else:  # self.mode == 'subgraph'
                subgraph_first = self.compute_func_subgraph(func_id_first)
                subgraph_second = self.compute_func_subgraph(func_id_second)
                pair_fields = {
                    f'{self.field_prefix}first': pickle.dumps(subgraph_first),
                    f'{self.field_prefix}second': pickle.dumps(subgraph_second),
                    f'{self.field_prefix}first_nodes': len(subgraph_first),
                    f'{self.field_prefix}second_nodes': len(subgraph_second),
                    f'{self.field_prefix}first_instrs': self.compute_subgraph_instrs(subgraph_first),
                    f'{self.field_prefix}second_instrs': self.compute_subgraph_instrs(subgraph_second),
                    # In some cases, nx.is_isomorphic() and (less frequently) nx.vf2pp_is_isomorphic() do not terminate,
                    # though nx.faster_could_be_isomorphic() almost always provides the correct answer
                    f'{self.field_prefix}is_likely_isomorphic': nx.faster_could_be_isomorphic(subgraph_first, subgraph_second),
                    # Embeddings have to be computed in the database to compute the top_callee_similarity
                    f'{self.field_prefix}top_callee_similarity_clap': self.compute_max_callee_similarity(func_id_first, subgraph_first, func_id_second, subgraph_second, 'clap'),
                    f'{self.field_prefix}top_callee_similarity_jtrans': self.compute_max_callee_similarity(func_id_first, subgraph_first, func_id_second, subgraph_second, 'jtrans'),
                    f'{self.field_prefix}top_callee_similarity_random': self.compute_max_callee_similarity(func_id_first, subgraph_first, func_id_second, subgraph_second, 'random'),
                }
            self.db.update_bcsd_pair(pair_id, pair_fields)
        print('Completed extending the dataset!')

    def ensure_fields_exist(self):
        if self.mode == 'compileopt':
            fields = {
                'compileopt_first': 'VARCHAR',
                'compileopt_second': 'VARCHAR',
            }
        elif self.mode == 'func_similarity':
            fields = {
                'func_similarity_clap': 'FLOAT',
                'func_similarity_jtrans': 'FLOAT',
                'func_similarity_random': 'FLOAT',
            }
        else:  # self.mode == 'subgraph'
            fields = {
                'first': 'BYTEA',
                'second': 'BYTEA',
                'first_nodes': 'INT',
                'second_nodes': 'INT',
                'first_instrs': 'INT',
                'second_instrs': 'INT',
                'is_likely_isomorphic': 'BOOLEAN',
                'top_callee_similarity_clap': 'FLOAT',
                'top_callee_similarity_jtrans': 'FLOAT',
                'top_callee_similarity_random': 'FLOAT',
            }
        for field, field_type in fields.items():
            self.db.add_table_column(f'bcsd_dataset{self.db.field_suffix}', f'{self.field_prefix}{field}', field_type)

    def compute_func_subgraph(self, func_id: int):
        func = self.db.get_func_position(func_id)
        callgraph = self.db.get_binary_callgraph(func['binary_id'])
        func_vaddr = str(func['vaddr'])
        subgraph_nodes = set()
        successors = {func_vaddr}
        subgraph_nodes.add(func_vaddr)
        for _ in range(self.call_depth):
            successors = set().union(*[callgraph.successors(node) for node in successors])
            subgraph_nodes.update(successors)
        subgraph = callgraph.subgraph(subgraph_nodes)
        callee_graph = subgraph.reverse()  # callees now point to callers to ease the training process, e.g. of GNNs
        func_tuples = self.db.get_binary_funcs(func['binary_id'], ['vaddr', 'func_id'], list(callee_graph.nodes))
        func_mapping = {func[0]: func[1] for func in func_tuples}
        str_func_mapping = {str(vaddr): func_id for vaddr, func_id in func_mapping.items()}
        func_id_graph = nx.relabel_nodes(callee_graph, str_func_mapping)
        return func_id_graph

    def compute_subgraph_instrs(self, subgraph: nx.DiGraph):
        func_instrs = self.db.get_funcs(list(subgraph), [f'n_instrs{self.db.field_suffix}'])
        return sum(func_values[0] for func_values in func_instrs.values())

    def compute_max_callee_similarity(self, first_id: int, first_subgraph: nx.DiGraph, second_id: int,
                                      second_subgraph: nx.DiGraph, model_name: str):
        if len(first_subgraph) == 1 or len(second_subgraph) == 1:
            return None
        self.db.model_name = model_name
        first_ids = [func_id for func_id in first_subgraph if func_id != first_id]
        first_embeddings = self.db.get_func_embeddings(first_ids)
        second_ids = [func_id for func_id in second_subgraph if func_id != second_id]
        second_embeddings = self.db.get_func_embeddings(second_ids)
        return max(
            torch.nn.functional.cosine_similarity(e1, e2, dim=0).item()
            for e1 in first_embeddings.values() for e2 in second_embeddings.values()
        )

    def compute_func_similarity(self, first_id: int, second_id: int, model_name: str):
        self.db.model_name = model_name
        embeddings = self.db.get_func_embeddings([first_id, second_id])
        return torch.nn.functional.cosine_similarity(embeddings[first_id], embeddings[second_id], dim=0).item()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inserts subgraphs and statistics of call graphs to the BCSD dataset')
    parser.add_argument('--start_id', type=int, required=True)
    parser.add_argument('--end_id', type=int, required=True)
    parser.add_argument('--mode', type=str, choices=MODE_OPTIONS, default='subgraph')
    parser.add_argument('--call_depth', type=int, default=1)  # only relevant for subgraph mode
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    dataset_extender = BscdDatasetExtender(
        start_id=args.start_id,
        end_id=args.end_id,
        call_depth=args.call_depth,
        stripped=args.stripped,
        mode=args.mode
    )
    dataset_extender.run()
