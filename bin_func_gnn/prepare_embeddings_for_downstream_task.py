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
from torch_geometric.utils import from_networkx

import utils
from bin_func_gnn import NormGCN, NormGAT
from ida_db import IdaDB

BACKBONE_OPTIONS = ['clap', 'jtrans', 'random']
MODEL_OPTIONS = BACKBONE_OPTIONS + ['gcn', 'gat', 'avg']


class EmbeddingPreparer:
    def __init__(self, output_file: str, model_name: str, model_path: str, backbone: str, call_depth: int,
                 ignore_mangled: bool, device: str, stripped: bool):
        self.output_file = output_file
        self.call_depth = call_depth
        self.ignore_mangled = ignore_mangled
        self.device = utils.torch_device(device)
        self.stripped = stripped

        if model_name in BACKBONE_OPTIONS:
            self.model = None  # we don't load the model as the embeddings have been pre-computed for our dataset
            backbone = model_name
        elif model_name == 'avg':
            self.model = None
        else:
            if model_name == 'gcn':
                self.model = NormGCN(768, 768, self.call_depth).to(self.device)
            elif model_name == 'gat':
                self.model = NormGAT(768, 768, self.call_depth).to(self.device)
            else:
                raise ValueError(f'{model_name=} not in {MODEL_OPTIONS}')
            self.model.load_state_dict(torch.load(model_path, weights_only=True))
            self.model.eval()
        self.db = IdaDB(model_name=backbone, stripped=self.stripped)

    def run(self):
        subgraph_query_addition = f', subgraph{self.call_depth}_first' if self.call_depth > 0 else ''
        query = f'SELECT func_id_first, func_name, dataset_split{subgraph_query_addition} FROM bcsd_dataset_stripped'
        funcs = self.db._get_query_results(query)
        embeddings_dict = {}
        for counter, func in enumerate(funcs, 1):
            if counter % 1000 == 0:
                print(f'Processing function {counter: >7}/{len(funcs)}')
            # Ignore mangled C++ function names
            if (self.ignore_mangled and func[1].startswith('_Z')) or func[2] not in ['train', 'train_val', 'test']:
                continue
            func_id = func[0]
            if self.call_depth == 0:
                embedding = self.db.get_func_embeddings([func_id])[func_id]
            else:
                subgraph = pickle.loads(func[3])
                embedding = self.compute_embedding(func_id, subgraph)
            embeddings_dict[func_id] = embedding.cpu()
        with open(self.output_file, 'wb') as f:
            pickle.dump(dict(embeddings_dict), f)
        print(f'Completed preparing {len(embeddings_dict)} of {len(funcs)} embeddings for downstream task evaluation')

    def compute_embedding(self, func_id, func_subgraph):
        input_embeddings = self.db.get_func_embeddings(list(func_subgraph), device=self.device)
        nx.set_node_attributes(func_subgraph, input_embeddings, 'embeddings')
        if self.model is None:  # avg model
            subgraph_embeddings = [node[1] for node in func_subgraph.nodes(data='embeddings')]
            return torch.stack(subgraph_embeddings).mean(dim=0)
        else:
            with torch.no_grad():
                func_index = list(func_subgraph).index(func_id)
                torch_graph = from_networkx(func_subgraph).to(self.device)
                out = self.model(torch_graph['embeddings'], torch_graph.edge_index)
                return out[func_index]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepares embeddings based on prepared dataset')
    parser.add_argument('--output_file', type=str, required=True)
    parser.add_argument('--model_name', type=str, choices=MODEL_OPTIONS, required=True)
    parser.add_argument('--model_path', type=str)  # path to GNN
    parser.add_argument('--backbone', type=str, choices=BACKBONE_OPTIONS, default='clap')  # not needed for pre-trained models
    parser.add_argument('--call_depth', type=int, default=0)
    parser.add_argument('--ignore_mangled', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    embedding_preparer = EmbeddingPreparer(
        output_file=args.output_file,
        model_name=args.model_name,
        model_path=args.model_path,
        backbone=args.backbone,
        call_depth=args.call_depth,
        ignore_mangled=args.ignore_mangled,
        device=args.device,
        stripped=args.stripped,
    )
    embedding_preparer.run()
