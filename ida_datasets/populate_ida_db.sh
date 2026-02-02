#!/bin/bash

# Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

# Copyright 2026 by Moritz Dannehl, Samuel Valenzuela, and Johannes Kinder.

# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

# You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

FOLDER="$1"

# Create file list if it does not exist
FILELIST=$(basename "$FOLDER").txt
if [ ! -f "$FILELIST" ]; then
    # We shuffle the file list so that "problematic" files are not stacked
    # IDA & JSON file exclusions can be removed if none exist in the file system
    find "$FOLDER" -type f ! -name "*.i64" ! -name "*.id0" ! -name "*.id1" ! -name "*.id2" ! -name "*.nam" ! -name "*.til" ! -name "*.json" | shuf > "$FILELIST"
fi

parallel -j60 --bar --joblog joblog.txt --resume-failed \
  python binary_processor.py \
    --ida_path /opt/idapro-7.6/idat64 \
    --prefix "$FOLDER" \
    --log_file populate_ida_db.log \
    --input {} :::: $FILELIST
