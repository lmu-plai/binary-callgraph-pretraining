"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import csv
import logging
import random
from collections import defaultdict

from ida_db import IdaDB, DB_SCHEMAS


def get_dataset_binaries(filename):
    with open(filename, 'r') as file:
        dataset_csv = csv.DictReader(file)
        binaries = [row['proj'] for row in dataset_csv]
    return binaries


class BscdDatasetBuilder:

    def __init__(self, stripped: bool, split_dir: str, random_seed: int):
        self.db = IdaDB(stripped=stripped)
        self.train_binaries = get_dataset_binaries(f'{split_dir}/train.csv')
        self.test_binaries = get_dataset_binaries(f'{split_dir}/test.csv')
        random.seed(random_seed)

    def _get_binary_split(self, binary_name):
        if binary_name in self.train_binaries:
            return 'train'
        elif binary_name in self.test_binaries:
            return 'test'
        return None

    def build_dataset(self):
        # Only run the following line when setting up a new table
        self.db._update_db(DB_SCHEMAS[f'bcsd_dataset{self.db.field_suffix}'])

        binary_names_query = 'SELECT DISTINCT name FROM binaries'
        binary_names_table = self.db._get_query_results(binary_names_query)
        binary_names = [row[0] for row in binary_names_table]
        processed_binary_names_query = f'SELECT DISTINCT binary_name FROM bcsd_dataset{self.db.field_suffix}'
        processed_binary_names_table = self.db._get_query_results(processed_binary_names_query)
        processed_binary_names = [row[0] for row in processed_binary_names_table]
        for i, binary_name in enumerate(binary_names, 1):
            if binary_name in processed_binary_names:
                logging.info(f'Processed {i: >6} of {len(binary_names): >6} | name (already in table): {binary_name}')
                continue
            binary_split = self._get_binary_split(binary_name)
            binary_ids_query = f'SELECT binary_id FROM binaries WHERE name = %s'
            binary_ids_table = self.db._get_query_results(binary_ids_query, (binary_name,))
            binary_ids = tuple(row[0] for row in binary_ids_table)
            func_names_query = (f"SELECT DISTINCT name{self.db.field_suffix} FROM binary_functions WHERE binary_id IN %s"
                                f" AND name{self.db.field_suffix} NOT LIKE 'sub_%'")
            func_names = self.db._get_query_results(func_names_query, (binary_ids,))
            for func_name in func_names:
                funcs_query = (f'SELECT func_id, opcode_hash{self.db.field_suffix} FROM binary_functions'
                               f' WHERE name{self.db.field_suffix} = %s AND binary_id IN %s'
                               f' AND n_instrs{self.db.field_suffix} > 3')
                funcs = self.db._get_query_results(funcs_query, (func_name, binary_ids))
                hash_dict = defaultdict(list)
                for func in funcs:
                    hash_dict[func[1]].append(func[0])
                if len(hash_dict) < 2:
                    continue
                hashes = random.sample(list(hash_dict.keys()), 2)
                func_id_first = random.choice(hash_dict[hashes[0]])
                func_id_second = random.choice(hash_dict[hashes[1]])
                self.db.insert_bscd_pair(func_id_first, func_id_second, binary_name, func_name, binary_split, commit=False)
            self.db.conn.commit()
            logging.info(f'Processed {i: >6} of {len(binary_names): >6} | name: {binary_name}')


if __name__ == '__main__':
    # Please note that this script may take almost two weeks if not parallelized
    parser = argparse.ArgumentParser(description='Creates a BCSD dataset with non-identical function pairs')
    parser.add_argument('--stripped', type=bool, default=False)
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--split_dir', type=str, default='binary_corp_split/')
    parser.add_argument('--log_file', type=str, default='bcsd_dataset_builder.log')
    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log_file,
        format='[%(levelname)s] %(asctime)s %(module)s:%(funcName)s %(message)s',
        encoding='utf-8',
        level=logging.DEBUG,
    )
    dataset_creator = BscdDatasetBuilder(stripped=args.stripped, split_dir=args.split_dir, random_seed=args.random_seed)
    dataset_creator.build_dataset()
