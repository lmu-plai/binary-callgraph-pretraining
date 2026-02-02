"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import csv

from ida_db import IdaDB


class BscdDatasetTrainValUpdater:
    def __init__(self, stripped: bool, split_dir: str):
        self.db = IdaDB(stripped=stripped)
        self.split_dir = split_dir

    def run(self):
        self.update_split_label()
        self.update_split_id()

    def update_split_label(self):
        print('Starting dataset_split update... (This should take less than a minute)')
        train_val_binaries = tuple(set(get_dataset_binaries(f'{self.split_dir}/train_val.csv')))
        reset_train_val_query = (f"UPDATE bcsd_dataset{self.db.field_suffix} SET dataset_split = 'train'"
                                 f" WHERE dataset_split = 'train_val'")
        self.db._update_db(reset_train_val_query)
        update_train_val_query = (f"UPDATE bcsd_dataset{self.db.field_suffix} SET dataset_split = 'train_val'"
                                  f" WHERE binary_name IN %s")
        self.db._update_db(update_train_val_query, (train_val_binaries,))
        print('Completed dataset_split update')

    def update_split_id(self):
        print('Starting split_id update... (This should take less than an hour)')
        splits = ['train', 'train_val', 'test']
        for split in splits:
            print(f'Updating split_id for {split}...')
            sorted_ids_query = (f'SELECT pair_id FROM bcsd_dataset{self.db.field_suffix}'
                                f' WHERE dataset_split = %s ORDER BY pair_id ASC')
            sorted_ids_rows = self.db._get_query_results(sorted_ids_query, (split,))
            for i, row in enumerate(sorted_ids_rows):
                pair_id = row[0]
                self.db.update_bcsd_pair(pair_id, {'split_id': i})
            print(f'Completed split_id update for {split}')
        print('Completed split_id update')


def get_dataset_binaries(filename):
    with open(filename, 'r') as file:
        dataset_csv = csv.DictReader(file)
        binaries = [row['proj'] for row in dataset_csv]
    return binaries

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Updates the validation set of the BCSD dataset. Before running this'
                                                 ' script, the table requires an integer column named "split_id".')
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--split_dir', type=str, default='binary_corp_split/')
    args = parser.parse_args()

    dataset_extender = BscdDatasetTrainValUpdater(
        stripped=args.stripped,
        split_dir=args.split_dir
    )
    dataset_extender.run()
