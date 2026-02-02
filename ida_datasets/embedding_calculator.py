"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import logging
import pickle

import torch
from transformers import AutoTokenizer, AutoModel

import jtrans
import utils
from ida_db import IdaDB

MODEL_OPTIONS = ['clap', 'jtrans', 'random']


class EmbeddingCalculator:
    def __init__(self, model_name: str, device: str, start_id: int):
        self.db = IdaDB(model_name=model_name)
        self.device = utils.torch_device(device)
        self.start_id = start_id
        self.model_name = model_name
        torch.manual_seed(0)  # only relevant for self.model_name == 'random'
        if self.model_name not in MODEL_OPTIONS:
            raise ValueError(f'{model_name=} not in {MODEL_OPTIONS}')
        elif self.model_name == 'random' and self.start_id != 1:
            raise ValueError(f'{start_id=} not supported for {model_name=}. Only 1 is supported for reproducibility.')
        elif self.model_name == 'clap':
            self.tokenizer = AutoTokenizer.from_pretrained("hustcw/clap-asm", trust_remote_code=True)
            self.encoder = AutoModel.from_pretrained('hustcw/clap-asm', trust_remote_code=True).to(self.device)
        elif self.model_name == 'jtrans':
            self.tokenizer = jtrans.get_tokenizer()
            self.encoder = jtrans.get_model().to(self.device)

    def run(self):
        # The binary_functions database is expected to have entries with ids from 1 to n (n = number of rows)
        for func_id in range(self.start_id, self.db.get_table_size('binary_functions') + 1):
            func_values = self.compute_func_fields(func_id)
            self.db.update_func(func_id, func_values)
            if func_id % args.log_step_size == 0:
                logging.info(f'Processed {func_id: >10} functions')
            func_id += 1
        logging.info(f'Completed processing all functions')

    def compute_func_fields(self, func_id):
        func = self.get_func_preproc(func_id)
        embeddings = self.compute_func_embeddings(func)
        p_embeddings = [pickle.dumps(embedding.cpu()) for embedding in embeddings]
        if func[1] is None:
            func_values = {f'pretrain_{self.model_name}': p_embeddings[0]}
        elif func[0] is None:
            func_values = {f'pretrain_{self.model_name}_stripped': p_embeddings[0]}
        else:
            func_values = {f'pretrain_{self.model_name}': p_embeddings[0],
                           f'pretrain_{self.model_name}_stripped': p_embeddings[1]}
        return func_values

    def get_func_preproc(self, func_id):
        if self.model_name == 'random':
            preproc_fields = ['name', 'name_stripped']
        else:
            preproc_fields = [f'preproc_{self.model_name}', f'preproc_{self.model_name}_stripped']
        return self.db.get_funcs([func_id], preproc_fields)[func_id]

    def compute_func_embeddings(self, func):
        if self.model_name == 'random':
            random_embedding = torch.randn(768)
            return [random_embedding, random_embedding]  # duplicate as two fields may need to be filled
        preproc_inputs = [pickle.loads(preproc_input) for preproc_input in func if preproc_input is not None]
        if self.model_name == 'clap':
            tokens = self.tokenizer(preproc_inputs, padding=True, return_tensors='pt')
        elif self.model_name == 'jtrans':
            tokens = self.tokenizer(preproc_inputs, add_special_tokens=True, max_length=512, padding='max_length',
                                    truncation=True, return_tensors='pt')
        else:
            tokens = None
        with torch.no_grad():
            embeddings = self.encoder(**(tokens.to(self.device)))
        if self.model_name == 'jtrans':
            embeddings = embeddings.pooler_output
        return embeddings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Computes and inserts embeddings into the database')
    parser.add_argument('--model_name', type=str, choices=MODEL_OPTIONS, default='clap')
    parser.add_argument('--log_file', type=str)
    parser.add_argument('--log_step_size', type=int, default=1000)
    parser.add_argument('--start_id', type=int, default=1)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log_file,
        format='[%(levelname)s] %(asctime)s %(module)s:%(funcName)s %(message)s',
        encoding='utf-8',
        level=logging.DEBUG,
    )

    embedding_calculator = EmbeddingCalculator(args.model_name, args.device, args.start_id)
    embedding_calculator.run()
