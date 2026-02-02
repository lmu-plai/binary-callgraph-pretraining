"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import networkx as nx
from torch.utils.data import Dataset

from ida_db import IdaDB


class BinaryTwinFuncDataset(Dataset):
    def __init__(self, db: IdaDB, split: str, call_depth: int = 0, preload_data: bool = True):
        split_options = ['train', 'train_val', 'test']
        if split not in split_options:
            raise ValueError(f'{split=} not in {split_options}')
        self.split = split
        self.call_depth = call_depth
        self.db = db
        self.dataset_len = self.db.get_bcsd_dataset_size(self.split)
        self.preload_data = preload_data
        if self.preload_data:
            self.func_pairs = [self._load_func_pair(i) for i in range(self.dataset_len)]

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, index):
        if self.preload_data:
            return self.func_pairs[index]
        return self._load_func_pair(int(index))

    def _load_func_pair(self, index):
        func_pair = self.db.get_bcsd_split_pair(self.split, index, self.call_depth)
        for func in func_pair:
            if func['subgraph'] is None:
                func['subgraph'] = self.db.get_func_embeddings([func['func_id']], device='cpu')[func['func_id']]
            else:
                input_embeddings = self.db.get_func_embeddings(list(func['subgraph']), device='cpu')
                # Node ordering should be preserved: https://stackoverflow.com/q/70627421
                nx.set_node_attributes(func['subgraph'], input_embeddings, 'embeddings')
        return func_pair
