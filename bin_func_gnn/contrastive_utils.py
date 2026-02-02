"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

---

Portions of this file are derived from https://github.com/sthalles/SimCLR

Copyright (c) 2020 Thalles Silva

Licensed under the MIT License. See LICENSE-MIT-SimCLR.txt

"""

import csv
from pathlib import Path

import torch
from torch_geometric.data import Batch
from torch_geometric.utils import from_networkx


# Copied and slightly adapted from https://github.com/sthalles/SimCLR/blob/master/simclr.py
# Here, the features should be passed as follows: [x1, x1', x2, x2', x3, x3', ...]
def info_nce_loss(features, device, batch_size: int, temperature: float = 1):
    # With the cross entropy loss, only 2 views per instance are possible; otherwise take a look at this thread:
    # https://github.com/sthalles/SimCLR/issues/33#issuecomment-1003500998
    labels = torch.tensor([i for i in range(batch_size) for _ in range(2)])
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)

    # This should only have an effect if the pre-trained backbone model doesn't normalize the features anyhow
    features = torch.nn.functional.normalize(features, dim=1)

    similarity_matrix = torch.matmul(features, features.T)

    # Discard the main diagonal from labels and similarities matrices
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

    # Ensure that positives are at index 0 for each instance
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / temperature
    return logits, labels


def compute_updated_embeddings(func_dicts: list, model, device):
    new_embeddings = list()
    func_indices = [list(func['subgraph']).index(func['func_id']) for func in func_dicts]  # index != 0 in many cases
    data_list = [from_networkx(func['subgraph'], group_node_attrs=['embeddings']) for func in func_dicts]
    batch = Batch.from_data_list(data_list).to(device)
    out = model(batch.x, batch.edge_index, batch=batch.batch, batch_size=len(func_dicts))
    for i, func_index in enumerate(func_indices):
        graph_indices = (batch.batch == i).nonzero(as_tuple=True)[0]
        new_embeddings.append(out[graph_indices[func_index]])
    new_embeddings = torch.stack(new_embeddings)
    return new_embeddings


def write_results_to_csv(output_file: str, eval_config: dict, metric_results: dict):
    file_path = Path(output_file)
    file_exists = file_path.is_file()
    with file_path.open('a+', newline='') as file:
        csv_entry = eval_config | metric_results
        csv_writer = csv.DictWriter(file, fieldnames=csv_entry.keys())
        if not file_exists:
            csv_writer.writeheader()
        csv_writer.writerow(csv_entry)
