"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import pickle

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import utils
from contrastive_utils import write_results_to_csv
from ida_db import IdaDB


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, hidden_layers: int):
        super(MLP, self).__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class ModelEvaluatorCOD:
    def __init__(self, cod_data_path: str, embeddings_path: str, db_field_name: str, output_file: str,
                 hidden_layers: int, hidden_dim: int, lr: float, epochs: int, batch_size: int, random_seed, device: str):
        self.cod_data_path = cod_data_path
        self.embeddings_path = embeddings_path
        self.db_field_name = db_field_name
        self.output_file = output_file
        self.hidden_layers = hidden_layers
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_seed = random_seed
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        self.device = utils.torch_device(device)
        self.db = IdaDB()
        self.labels = ['O0', 'O1', 'O2', 'O3', 'Os']

    def run(self):
        with open(self.cod_data_path, 'rb') as f:
            cod_data = pickle.load(f)
        with open(self.embeddings_path, 'rb') as f:
            embeddings = pickle.load(f)
        # Note that train_val is not needed for this downstream task
        train_func_ids, X_train, y_train = self.prepare_data(cod_data['train'], embeddings)
        test_func_ids, X_test, y_test = self.prepare_data(cod_data['test'], embeddings)
        print('Data prepared for COD task')
        y_pred = self.train_and_predict(X_train, y_train, X_test)
        self.compute_and_write_results_to_csv(y_test, y_pred)
        if self.db_field_name:
            self.save_predictions(test_func_ids, y_pred)

    def prepare_data(self, data, embeddings):
        func_ids = [func_id for func_id, _ in data]
        X_list = [embeddings[func_id].numpy() for func_id in func_ids]
        X = torch.tensor(np.array(X_list), dtype=torch.float32).to(self.device)
        y_list = [self.labels.index(label) for _, label in data]
        y = torch.tensor(np.array(y_list), dtype=torch.int64).to(self.device)
        return func_ids, X, y

    def train_and_predict(self, X_train, y_train, X_test):
        input_dim = X_train.shape[1]
        output_dim = len(self.labels)
        if self.hidden_layers == 0:
            model = nn.Linear(input_dim, output_dim).to(self.device)
        else:
            model = MLP(input_dim, self.hidden_dim, output_dim, self.hidden_layers).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        for epoch in range(self.epochs):
            print(f'Starting epoch {epoch}/{self.epochs}')
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X.to(self.device))
                loss = criterion(outputs, batch_y.to(self.device))
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            outputs = model(X_test)
        return torch.argmax(outputs, dim=1).cpu().numpy()

    def compute_and_write_results_to_csv(self, y_test, y_pred):
        accuracy = accuracy_score(y_test.cpu().numpy(), y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test.cpu().numpy(), y_pred, average='macro')
        eval_config = {
            'embeddings': self.embeddings_path,
            'hidden_layers': self.hidden_layers,
            'hidden_dim': self.hidden_dim,
            'lr': self.lr,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'seed': self.random_seed,
            'db_field': self.db_field_name,
        }
        metric_results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
        }
        write_results_to_csv(self.output_file, eval_config, metric_results)

    def save_predictions(self, func_ids, y_pred):
        db = IdaDB()
        db.add_table_column('bcsd_dataset_stripped', f'cod_pred_{self.db_field_name}', 'VARCHAR')
        for func_id, label_id in zip(func_ids, y_pred):
            db_values = {f'cod_pred_{self.db_field_name}': self.labels[label_id]}
            db._update_entry('bcsd_dataset_stripped', 'func_id_first', func_id, db_values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--embeddings_path', required=True)
    parser.add_argument('--cod_data_path', type=str, default='cod/cod_data.pickle')
    parser.add_argument('--hidden_layers', type=int, default=0)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--db_field_name', type=str)  # will not save to database if not set
    parser.add_argument('--output_file', type=str, default='results/results_cod.csv')
    args = parser.parse_args()

    evaluator = ModelEvaluatorCOD(
        cod_data_path=args.cod_data_path,
        embeddings_path=args.embeddings_path,
        db_field_name=args.db_field_name,
        output_file=args.output_file,
        hidden_layers=args.hidden_layers,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        random_seed=args.random_seed,
        device=args.device,
    )
    evaluator.run()
