"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse

import torch
from torch.utils.data import DataLoader

import utils
from binary_twin_func_dataset import BinaryTwinFuncDataset
from contrastive_utils import info_nce_loss, compute_updated_embeddings, write_results_to_csv
from bin_func_gnn import NormGCN, NormGAT
from ida_db import IdaDB

BACKBONE_OPTIONS = ['clap', 'jtrans', 'random']
MODEL_OPTIONS = BACKBONE_OPTIONS + ['gcn', 'gat', 'avg']


class ModelEvaluatorBCSD:
    def __init__(self, model_name: str, model_path: str, backbone: str, call_depth: int, stripped: bool,
                 batch_size: int, split: str, random_seed: int, device: str, preload_data: bool, db_field_name: str,
                 output_file: str):
        self.call_depth = call_depth
        self.stripped = stripped
        self.batch_size = batch_size
        self.split = split
        self.random_seed = random_seed
        torch.manual_seed(self.random_seed)
        self.preload_data = preload_data
        self.db_field_name = db_field_name
        self.output_file = output_file

        self.model_device = utils.torch_device(device)
        self.metric_device = 'cpu'  # this avoids an out of memory error for large batch sizes (e.g., 10000)

        if model_name in BACKBONE_OPTIONS:
            self.model = None  # we don't load the model as the embeddings have been pre-computed for our dataset
            self.model_name = model_name
            self.backbone = self.model_name
        elif model_name == 'avg':
            self.model = None
            self.model_name = f'avg_{backbone}_depth_{call_depth}'
            self.backbone = backbone
        else:
            if model_name == 'gcn':
                self.model = NormGCN(768, 768, self.call_depth).to(self.model_device)
            elif model_name == 'gat':
                self.model = NormGAT(768, 768, self.call_depth).to(self.model_device)
            else:
                raise ValueError(f'{model_name=} not in {MODEL_OPTIONS}')
            self.model.load_state_dict(torch.load(model_path, weights_only=True))
            self.model.eval()
            self.model_name = model_path
            self.backbone = backbone

        self.db = IdaDB(model_name=self.backbone, stripped=self.stripped)

    def run(self):
        if self.db_field_name:
            self.db.add_table_column(f'bcsd_dataset{self.db.field_suffix}', f'rank_first_{self.db_field_name}', 'INT')
            self.db.add_table_column(f'bcsd_dataset{self.db.field_suffix}', f'rank_second_{self.db_field_name}', 'INT')
        metric_results = self.compute_metric_results()
        eval_config = {
            'model': self.model_name,
            'batch_size': self.batch_size,
            'split': self.split,
            'stripped': self.stripped,
            'seed': self.random_seed,
            'db_field': self.db_field_name,
        }
        write_results_to_csv(self.output_file, eval_config, metric_results)

    def compute_metric_results(self):
        test_dataset = BinaryTwinFuncDataset(db=self.db, split=self.split, call_depth=self.call_depth,
                                             preload_data=self.preload_data)
        # Batches are lists of dict tuples (func pairs) to work with the database interface
        collate_fn = lambda batch: batch
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=collate_fn,
                                 drop_last=True)

        recall_scores = list()
        mrr_scores = list()

        with torch.no_grad():
            for batch in test_loader:
                flattened_func_dicts = [func for func_pair in batch for func in func_pair]
                if self.call_depth == 0:
                    out_embeddings = [func['subgraph'].to(self.metric_device) for func in flattened_func_dicts]
                    out_embeddings = torch.stack(out_embeddings)
                elif self.model_name.startswith('avg'):
                    out_embeddings = []
                    for func in flattened_func_dicts:
                        subgraph_embeddings = [node[1] for node in func['subgraph'].nodes(data='embeddings')]
                        out_embeddings.append(torch.stack(subgraph_embeddings).mean(dim=0).to(self.metric_device))
                    out_embeddings = torch.stack(out_embeddings)
                else:
                    out_embeddings = compute_updated_embeddings(flattened_func_dicts, self.model, self.model_device)
                    out_embeddings = out_embeddings.to(self.metric_device)
                logits, labels = info_nce_loss(out_embeddings, self.metric_device, self.batch_size)
                ranks = compute_ranks(logits, labels)
                batch_recall = (ranks == 1).float().mean().item()
                recall_scores.append(batch_recall)
                batch_mrr = (1 / ranks).float().mean().item()
                mrr_scores.append(batch_mrr)
                if self.db_field_name:
                    for i in range(0, len(flattened_func_dicts), 2):
                        self.db.update_bcsd_pair(flattened_func_dicts[i]['pair_id'], {
                            f'rank_first_{self.db_field_name}': ranks[i].item(),
                            f'rank_second_{self.db_field_name}': ranks[i + 1].item(),
                        })
                print(f'{batch_recall=}')
                print(f'   {batch_mrr=}')
        recall = torch.tensor(recall_scores).mean().item()
        mrr = torch.tensor(mrr_scores).mean().item()
        print(f'{recall=}')
        print(f'   {mrr=}')
        return {
            'recall': recall,
            'mrr': mrr,
        }


def compute_ranks(logits, labels):
    sorted_indices = torch.argsort(logits, dim=1, descending=True)
    label_mask = (sorted_indices == labels.view(-1, 1)).byte()
    return label_mask.argmax(dim=1) + 1  # + 1 because the best rank is 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluates models on the BCSD task given call graphs')
    parser.add_argument('--model_name', type=str, choices=MODEL_OPTIONS, required=True)
    parser.add_argument('--model_path', type=str)  # path to GNN
    parser.add_argument('--backbone', type=str, choices=BACKBONE_OPTIONS, default='clap')  # not needed for pre-trained models
    parser.add_argument('--call_depth', type=int, default=0)
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--batch_size', type=int, default=1000)  # number of function pairs
    parser.add_argument('--dataset_split', type=str, default='test')
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto')  # this concerns the GNN only
    parser.add_argument('--preload_data', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--db_field_name', type=str)  # will not save to database if not set
    parser.add_argument('--output_file', type=str, default='results/results_bcsd.csv')
    args = parser.parse_args()

    model_evaluator_bcsd = ModelEvaluatorBCSD(
        model_name=args.model_name,
        model_path=args.model_path,
        backbone=args.backbone,
        call_depth=args.call_depth,
        stripped=args.stripped,
        batch_size=args.batch_size,
        split=args.dataset_split,
        random_seed=args.random_seed,
        device=args.device,
        preload_data=args.preload_data,
        db_field_name=args.db_field_name,
        output_file=args.output_file,
    )
    model_evaluator_bcsd.run()
