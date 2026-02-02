"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Moritz Dannehl, Samuel Valenzuela, and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
import hashlib
import json
import logging
import pathlib
import pickle
import re
import shutil
import subprocess
import sys
import tempfile

import networkx as nx

from ida_db import IdaDB


def parse_gdl_callgraph_to_nx(gdl_file: pathlib.Path, func_names: dict):
    func_addr_dict = {name: addr for addr, name in func_names.items()}
    with open(gdl_file) as f:
        gdl_data = f.read()
    gdl_lines = gdl_data.splitlines()
    id_to_addr_dict = dict()
    node_pattern = re.compile(r'title: "([^"]+)" label: "([^"]+)"')
    edge_pattern = re.compile(r'sourcename: "([^"]+)" targetname: "([^"]+)"')
    graph = nx.DiGraph()
    for gdl_line in gdl_lines:
        try:
            if gdl_line.startswith('node:'):
                func_id, func_name = node_pattern.search(gdl_line).groups()
                func_addr = func_addr_dict[func_name]
                id_to_addr_dict[func_id] = func_addr
                graph.add_node(func_addr)
            elif gdl_line.startswith('edge:'):
                caller_id, callee_id = edge_pattern.search(gdl_line).groups()
                caller_addr = id_to_addr_dict[caller_id]
                callee_addr = id_to_addr_dict[callee_id]
                graph.add_edge(caller_addr, callee_addr)
        except KeyError:
            continue  # skip external function calls
    return graph


def ida_preprocess(bin_path: pathlib.Path, ida_path: pathlib.Path):
    path_to_script = pathlib.Path(__file__).parent / 'ida_preprocessor.py'
    subprocess.run([
        str(ida_path),
        '-c',  # this might only be needed during first run-through if IDA files are closed correctly
        '-A',
        '-S' + str(path_to_script),
        str(bin_path),
    ])

    ida_preproc_dict = dict()
    with open(bin_path.parent / (bin_path.name + '.clap_asm.json')) as f:
        ida_preproc_dict['clap_asm'] = json.load(f)
    with open(bin_path.parent / (bin_path.name + '.jtrans_asm.json')) as f:
        ida_preproc_dict['jtrans_asm'] = json.load(f)
    with open(bin_path.parent / (bin_path.name + '.func_names.json')) as f:
        ida_preproc_dict['func_names'] = json.load(f)
    ida_preproc_dict['callgraph'] = parse_gdl_callgraph_to_nx(bin_path.parent / (bin_path.name + '.gdl'), ida_preproc_dict['func_names'])

    (bin_path.parent / (bin_path.name + '.clap_asm.json')).unlink()
    (bin_path.parent / (bin_path.name + '.jtrans_asm.json')).unlink()
    (bin_path.parent / (bin_path.name + '.func_names.json')).unlink()
    (bin_path.parent / (bin_path.name + '.gdl')).unlink()
    (bin_path.parent / (bin_path.name + '.i64')).unlink()
    return ida_preproc_dict


def compute_func_fields(name, preproc_clap, preproc_jtrans):
    instr_list = [instr for _, instr in sorted(preproc_clap.items())]
    instr_str = '\n'.join(instr_list).encode('utf-8')
    instr_hash = hashlib.sha256(instr_str).hexdigest()
    opcode_list = [instr.split()[0] for instr in instr_list]
    opcode_str = '\n'.join(opcode_list).encode('utf-8')
    opcode_hash = hashlib.sha256(opcode_str).hexdigest()
    return {
        'name': name,
        'hash': instr_hash,
        'opcode_hash': opcode_hash,
        'n_instrs': len(preproc_clap),
        'preproc_clap': pickle.dumps(preproc_clap),
        # 'pretrain_clap' should be computed in a separate script
        'preproc_jtrans': pickle.dumps(preproc_jtrans),
        # 'pretrain_jtrans' should be computed in a separate script
    }


def process_binary(prefix: pathlib.Path, bin_path: pathlib.Path, ida_path: pathlib.Path):
    db = IdaDB()
    intermedpath = bin_path.relative_to(prefix)
    compileopt = intermedpath.parts[0]
    pkg = intermedpath.parts[1]
    basepath = prefix / compileopt / pkg
    relpath = bin_path.relative_to(basepath)
    bin_id = db.get_or_insert_binary(
        relpath=str(relpath),
        name=str(relpath).rsplit('-', 2)[0],
        filehash=compute_hash(bin_path),
        pkg=pkg,
        compileopt=compileopt,
    )

    preprocessed_dict = ida_preprocess(bin_path, ida_path)
    with tempfile.TemporaryDirectory() as td:
        stripped_bin_path = shutil.copy2(str(bin_path), td)
        subprocess.run([
            'strip',
            str(stripped_bin_path),
        ])
        stripped_preproc_dict = ida_preprocess(pathlib.Path(stripped_bin_path), ida_path)
    db.update_binary(bin_id, {
        'callgraph': pickle.dumps(preprocessed_dict['callgraph']),
        'callgraph_stripped': pickle.dumps(stripped_preproc_dict['callgraph']),
    })

    for addr in preprocessed_dict['func_names']:
        func_id = db.get_or_insert_func(bin_id, addr)
        func_fields = compute_func_fields(
            preprocessed_dict['func_names'][addr],
            preprocessed_dict['clap_asm'][addr],
            preprocessed_dict['jtrans_asm'][addr],
        )
        db.update_func(func_id, func_fields)
    for addr in stripped_preproc_dict['func_names']:
        func_id = db.get_or_insert_func(bin_id, addr)
        stripped_fields = compute_func_fields(
            stripped_preproc_dict['func_names'][addr],
            stripped_preproc_dict['clap_asm'][addr],
            stripped_preproc_dict['jtrans_asm'][addr],
        )
        stripped_fields = {f"{field}_stripped": value for field, value in stripped_fields.items()}
        db.update_func(func_id, stripped_fields)


def compute_hash(filepath):
    buf_size = 65536
    m = hashlib.sha256()
    with open(filepath, 'rb') as fo:
        while True:
            data = fo.read(buf_size)
            if not data:
                break
            m.update(data)
    h = m.hexdigest()
    return h


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyzes a binary using IDA and inserts preprocessed inputs into DB')
    parser.add_argument('--prefix', default='.')
    parser.add_argument('--input', type=str, nargs='*')
    parser.add_argument('--log_file', type=str)
    parser.add_argument('--ida_path', type=str)
    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log_file,
        format='[%(levelname)s] %(asctime)s %(module)s:%(funcName)s %(message)s',
        encoding='utf-8',
        level=logging.DEBUG,
    )

    failed = True
    prefix = pathlib.Path(args.prefix)
    ida_path = pathlib.Path(args.ida_path)
    for bin_file in args.input:
        bin_path = pathlib.Path(bin_file).absolute()
        if bin_path.exists() and bin_path.is_file():
            try:
                # We assume the bin_path is {prefix}/{compileopt}/{pkg}/path/to/bin_file
                process_binary(prefix, bin_path, ida_path)
                logging.info(f"SUCCESS: {bin_file}")
                failed = False
            except Exception as e:
                logging.warning(f"FAILED: {bin_file}: {str(e)}")
                print(e)
                failed = True
                raise
    if failed:
        sys.exit(1)
