"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import pathlib
import shutil


if __name__ == '__main__':
    parent_dir = pathlib.Path(__file__).resolve().parent
    old_root = parent_dir / 'BinaryCorp-Binaries'
    new_root = parent_dir / 'BinaryCorp-sorted'

    for split in ['train', 'test']:
        for file_path in (old_root / split).iterdir():
            parts = file_path.name.split('-')
            compileopt = parts[-2]
            pkg = '-'.join(parts[:-2])
            new_dir = new_root / compileopt / pkg
            new_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(file_path), str(new_dir / file_path.name))
    print(f'Completed restructuring of dataset folders')
