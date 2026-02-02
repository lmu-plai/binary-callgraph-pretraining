"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import pickle
from collections import defaultdict

from ida_db import IdaDB


class DatasetPreparer:
    def __init__(self, stripped: bool, output_file: str):
        self.stripped = stripped
        self.output_file = output_file
        self.db = IdaDB(stripped=self.stripped)

    def run(self):
        query = f'SELECT dataset_split, func_id_first, compileopt_first FROM bcsd_dataset{self.db.field_suffix}'
        funcs = self.db._get_query_results(query)
        cod_data = defaultdict(list)
        for counter, func in enumerate(funcs, 1):
            if counter % 100000 == 0:
                print(f'Processing function {counter: >7}/{len(funcs)}')
            cod_data[func[0]].append(func[1:])
        with open(self.output_file, 'wb') as f:
            pickle.dump(dict(cod_data), f)
        print(f'Completed preparing {sum(len(l) for l in cod_data.values())} of {len(funcs)} functions for COD evaluation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepares BCSD dataset for COD evaluation')
    parser.add_argument('--output_file', type=str, default='cod_data.pickle')
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    dataset_preparer = DatasetPreparer(stripped=args.stripped, output_file=args.output_file)
    dataset_preparer.run()
