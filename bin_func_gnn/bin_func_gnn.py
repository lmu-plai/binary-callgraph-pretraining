"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import datetime
from typing import Optional, List

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.nn import GAT, GCN
from torch_geometric.typing import Adj, OptTensor

import utils
from binary_twin_func_dataset import BinaryTwinFuncDataset
from contrastive_utils import info_nce_loss, compute_updated_embeddings
from ida_db import IdaDB

BACKBONE_OPTIONS = ['clap', 'jtrans', 'random']
GNN_OPTIONS = ['gcn', 'gat']
OPTIMIZER_OPTIONS = ['adam']


class NormGCN(GCN):
    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
        edge_attr: OptTensor = None,
        batch: OptTensor = None,
        batch_size: Optional[int] = None,
        num_sampled_nodes_per_hop: Optional[List[int]] = None,
        num_sampled_edges_per_hop: Optional[List[int]] = None,
    ) -> Tensor:
        embedding = super().forward(x, edge_index, edge_weight, edge_attr, batch, batch_size, num_sampled_nodes_per_hop, num_sampled_edges_per_hop)
        return torch.nn.functional.normalize(embedding, p=2, dim=1)


class NormGAT(GAT):
    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
        edge_attr: OptTensor = None,
        batch: OptTensor = None,
        batch_size: Optional[int] = None,
        num_sampled_nodes_per_hop: Optional[List[int]] = None,
        num_sampled_edges_per_hop: Optional[List[int]] = None,
    ) -> Tensor:
        embedding = super().forward(x, edge_index, edge_weight, edge_attr, batch, batch_size, num_sampled_nodes_per_hop, num_sampled_edges_per_hop)
        return torch.nn.functional.normalize(embedding, p=2, dim=1)


class BinFuncGNN:
    def __init__(self, gnn_type: str, backbone: str, call_depth: int, stripped: bool, batch_size: int, epochs: int,
                 validations_per_epoch: int, optimizer_type: str, optimizer_lr: float, optimizer_decay: float,
                 dropout: float, temperature: float, random_seed: int, device: str, preload_data: bool):
        self.time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        self.random_seed = random_seed
        torch.manual_seed(self.random_seed)
        torch.cuda.manual_seed_all(self.random_seed)
        self.device = utils.torch_device(device)
        self.backbone = backbone
        self.preload_data = preload_data
        self.stripped = stripped
        self.batch_size = batch_size
        self.epochs = epochs
        self.validations_per_epoch = validations_per_epoch
        self.call_depth = call_depth
        self.dropout = dropout
        self.gnn_type = gnn_type
        if self.gnn_type == 'gcn':
            self.gnn = NormGCN(768, 768, self.call_depth, dropout=self.dropout).to(self.device)
        elif self.gnn_type == 'gat':
            self.gnn = NormGAT(768, 768, self.call_depth, dropout=self.dropout).to(self.device)
        else:
            raise ValueError(f'{gnn_type=} not in {GNN_OPTIONS}')
        self.optimizer_type = optimizer_type
        self.optimizer_lr = optimizer_lr
        self.optimizer_decay = optimizer_decay
        if self.optimizer_type == 'adam':
            self.optimizer = torch.optim.Adam(self.gnn.parameters(), lr=self.optimizer_lr,
                                              weight_decay=self.optimizer_decay)
        else:
            raise ValueError(f'{optimizer_type=} not in {OPTIMIZER_OPTIONS}')
        self.temperature = temperature
        self.criterion = torch.nn.CrossEntropyLoss().to(self.device)
        self.db = IdaDB(model_name=self.backbone, stripped=self.stripped)
        self.config_str = self.time_str
        self.config_str += f'_{self.gnn_type}_checkpoint'
        self.config_str += f'_backbone_{self.backbone}'
        self.config_str += f'_stripped_{self.stripped}'
        self.config_str += f'_batch_{self.batch_size}'
        self.config_str += f'_depth_{self.call_depth}'
        self.config_str += f'_opt_{self.optimizer_type}'
        self.config_str += f'_lr_{self.optimizer_lr}'
        self.config_str += f'_decay_{self.optimizer_decay}'
        self.config_str += f'_dropout_{self.dropout}'
        self.config_str += f'_temp_{self.temperature}'
        self.config_str += f'_seed_{self.random_seed}'
        self.config_str += f'_chunks_{self.validations_per_epoch}'

    def compute_subset_dataloaders(self, dataset):
        shuffled_indices = torch.randperm(len(dataset))
        chunk_size = len(dataset) // self.validations_per_epoch // self.batch_size * self.batch_size
        # The last chunk will take any remaining elements and thus may be larger than other chunks
        last_chunk_size = len(dataset) - chunk_size * (self.validations_per_epoch - 1)
        chunk_sizes = [chunk_size] * (self.validations_per_epoch - 1) + [last_chunk_size]
        subset_indices = torch.split(shuffled_indices, chunk_sizes)
        subset_datasets = [Subset(dataset, indices) for indices in subset_indices]
        # Batches are lists of dict tuples (func pairs) to work with the database interface
        collate_fn = lambda batch: batch
        subset_dataloaders = [
            DataLoader(subset, batch_size=self.batch_size, collate_fn=collate_fn, drop_last=True)
            for subset in subset_datasets
        ]
        return subset_dataloaders

    def compute_loss(self, batch: list):
        flattened_func_dicts = [func for func_pair in batch for func in func_pair]
        new_embeddings = compute_updated_embeddings(flattened_func_dicts, self.gnn, self.device)
        logits, labels = info_nce_loss(new_embeddings, self.device, self.batch_size, self.temperature)
        loss = self.criterion(logits, labels)
        return loss

    def train(self):
        print('start')
        writer = SummaryWriter(f'runs/{self.config_str}')
        train_dataset = BinaryTwinFuncDataset(db=self.db, split='train', call_depth=self.call_depth,
                                              preload_data=self.preload_data)
        print('loaded train')
        train_val_dataset = BinaryTwinFuncDataset(db=self.db, split='train_val', call_depth=self.call_depth,
                                                  preload_data=self.preload_data)
        print('loaded train_val')

        batch_counter = 0
        for epoch_counter in range(self.epochs):
            train_loaders = self.compute_subset_dataloaders(train_dataset)
            train_val_loaders = self.compute_subset_dataloaders(train_val_dataset)
            for chunk_counter, (train_loader, train_val_loader) in enumerate(zip(train_loaders, train_val_loaders), 1):
                self.gnn.train()
                for batch in train_loader:
                    loss = self.compute_loss(batch)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    batch_counter += 1
                    writer.add_scalar("train_loss", loss, batch_counter)
                self.gnn.eval()
                loss_sum = 0
                with torch.no_grad():
                    for batch in train_val_loader:
                        loss_sum += self.compute_loss(batch)
                mean_loss = loss_sum / len(train_val_loader)
                writer.add_scalar("train_val_loss", mean_loss, batch_counter)
            print(f'Completed epoch {epoch_counter + 1}. Total batches so far: {batch_counter}')
            save_path = f'models/{self.config_str}__epoch_{epoch_counter + 1}.pth'
            torch.save(self.gnn.state_dict(), save_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Trains a new GNN to improve function embeddings using call graphs')
    parser.add_argument('--gnn_type', type=str, choices=GNN_OPTIONS, default='gat')
    parser.add_argument('--backbone', type=str, choices=BACKBONE_OPTIONS, default='clap')
    parser.add_argument('--call_depth', type=int, default=2)
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--batch_size', type=int, default=8192)  # number of function pairs
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--validations_per_epoch', type=int, default=10)
    parser.add_argument('--optimizer_type', choices=OPTIMIZER_OPTIONS, default='adam')
    parser.add_argument('--optimizer_lr', type=float, default=0.001)
    parser.add_argument('--optimizer_decay', type=float, default=0.0001)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--preload_data', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    gnn = BinFuncGNN(
        gnn_type=args.gnn_type,
        backbone=args.backbone,
        call_depth=args.call_depth,
        stripped=args.stripped,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validations_per_epoch=args.validations_per_epoch,
        optimizer_type=args.optimizer_type,
        optimizer_lr=args.optimizer_lr,
        optimizer_decay=args.optimizer_decay,
        dropout=args.dropout,
        temperature=args.temperature,
        random_seed=args.random_seed,
        device=args.device,
        preload_data=args.preload_data,
    )
    gnn.train()
