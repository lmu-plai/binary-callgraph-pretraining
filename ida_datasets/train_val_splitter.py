"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import csv
import random
from pathlib import Path


class TrainValSplitter:

    def __init__(self, val_split_ratio: float, split_dir: str, random_seed: int):
        self.val_split_ratio = val_split_ratio
        self.train_filename = f'{split_dir}/train.csv'
        self.val_filename = f'{split_dir}/train_val.csv'
        random.seed(random_seed)

    def run(self):
        if Path(self.val_filename).is_file():
            raise ValueError(f'File {self.val_filename} already exists. Please rename it and run this script again.')

        print('Starting train/val split...')
        with open(self.train_filename, 'r') as train_file, open(self.val_filename, 'w', newline='') as val_file:
            train_csv = csv.DictReader(train_file)
            train_rows = [row for row in train_csv]
            # Removing sorted makes the sampling non-deterministic
            train_binaries = sorted(set(row['proj'] for row in train_rows))
            len_val_binaries = int(self.val_split_ratio * len(train_binaries))
            test_binaries = random.sample(train_binaries, len_val_binaries)

            val_csv = csv.DictWriter(val_file, fieldnames=train_csv.fieldnames)
            val_csv.writeheader()
            for row in train_rows:
                if row['proj'] in test_binaries:
                    val_csv.writerow(row)
        print('Completed train/val split')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Creates a validation set as a subset of a train set')
    parser.add_argument('--val_split_ratio', type=float, default=0.2)  # slightly smaller than test
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--split_dir', type=str, default='binary_corp_split')
    args = parser.parse_args()
    train_val_splitter = TrainValSplitter(
        val_split_ratio=args.val_split_ratio,
        split_dir=args.split_dir,
        random_seed=args.random_seed
    )
    train_val_splitter.run()
