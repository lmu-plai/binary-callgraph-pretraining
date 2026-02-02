"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Moritz Dannehl, Samuel Valenzuela, and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import logging
import pickle

import psycopg2

DB_SCHEMAS = {
    # Note that abspath and basepath have been deprecated as issues arise if the data source is moved in the file system
    'binaries': """CREATE TABLE binaries(
                   binary_id SERIAL PRIMARY KEY,
                   abspath VARCHAR,
                   basepath VARCHAR,
                   relpath VARCHAR NOT NULL,
                   name VARCHAR NOT NULL,
                   filehash VARCHAR NOT NULL,
                   pkg VARCHAR NOT NULL,
                   compileopt VARCHAR NOT NULL,
                   callgraph BYTEA,
                   callgraph_stripped BYTEA,
                   UNIQUE(relpath)
                   );""",
    'binary_functions': """CREATE TABLE binary_functions(
                           func_id SERIAL PRIMARY KEY,  
                           binary_id INT NOT NULL,
                           vaddr INT NOT NULL,
                           name VARCHAR,
                           name_stripped VARCHAR,
                           hash VARCHAR,
                           hash_stripped VARCHAR,
                           opcode_hash VARCHAR,
                           opcode_hash_stripped VARCHAR,
                           n_instrs INT,
                           n_instrs_stripped INT,
                           preproc_clap BYTEA,
                           pretrain_clap BYTEA,
                           preproc_clap_stripped BYTEA,
                           pretrain_clap_stripped BYTEA,
                           preproc_jtrans BYTEA,
                           pretrain_jtrans BYTEA,
                           preproc_jtrans_stripped BYTEA,
                           pretrain_jtrans_stripped BYTEA,
                           pretrain_random BYTEA,
                           pretrain_random_stripped BYTEA,
                           UNIQUE(binary_id, vaddr),
                           CONSTRAINT fk_bin_id
                           FOREIGN KEY (binary_id) REFERENCES binaries(binary_id)
                           );""",
    'bcsd_dataset': """CREATE TABLE bcsd_dataset(
                       pair_id SERIAL PRIMARY KEY,
                       func_id_first INT NOT NULL,
                       func_id_second INT NOT NULL,
                       binary_name VARCHAR NOT NULL,
                       func_name VARCHAR NOT NULL,
                       dataset_split VARCHAR,
                       FOREIGN KEY (func_id_first) REFERENCES binary_functions(func_id),
                       FOREIGN KEY (func_id_second) REFERENCES binary_functions(func_id)
                       );""",
    'bcsd_dataset_stripped': """CREATE TABLE bcsd_dataset_stripped(
                       pair_id SERIAL PRIMARY KEY,
                       func_id_first INT NOT NULL,
                       func_id_second INT NOT NULL,
                       binary_name VARCHAR NOT NULL,
                       func_name VARCHAR NOT NULL,
                       dataset_split VARCHAR,
                       FOREIGN KEY (func_id_first) REFERENCES binary_functions(func_id),
                       FOREIGN KEY (func_id_second) REFERENCES binary_functions(func_id)
                       );""",
}


class IdaDB:
    def __init__(self, model_name: str = 'clap', stripped: bool = True,
                 user: str = 'TODO', password: str = 'TODO', dbname: str = 'TODO', host: str = 'TODO', port: str = 'TODO'):
        self.model_name = model_name
        self.stripped = stripped
        self.field_suffix = '_stripped' if self.stripped else ''
        user = user
        password = password
        dbname = dbname
        host = host
        port = port
        logging.debug(f'Connecting to PostgresDB at {user}@{host}:{port}::{dbname}...')
        self.conn = psycopg2.connect(
            user=user,
            password=password,
            dbname=dbname,
            host=host,
            port=port,
            connect_timeout=5,
        )
        self.cursor = self.conn.cursor()
        logging.debug('Connected.')

    def __del__(self):
        self.cursor.close()
        self.conn.close()

    def _initialize(self):
        for schema in DB_SCHEMAS.values():
            self._update_db(schema)

    def get_or_insert_binary(self, relpath, name, filehash, pkg, compileopt):
        query = 'SELECT binary_id FROM binaries b WHERE relpath = %s'
        res = self._get_query_results(query, (relpath,))
        if len(res) == 0:
            query = 'INSERT INTO binaries (relpath, name, filehash, pkg, compileopt) \
                     VALUES (%s, %s, %s, %s, %s, %s, %s)'
            self._update_db(query, (relpath, name, filehash, pkg, compileopt))
            return self.get_or_insert_binary(relpath, name, filehash, pkg, compileopt)
        elif len(res) == 1:
            return res[0][0]
        else:
            raise RuntimeError(f'More than one binary with {relpath=} found!')

    def get_binary(self, binary_id: int, fields: list[str]):
        query = f'SELECT {", ".join(fields)} FROM binaries WHERE {binary_id=}'
        return self._get_query_results(query)

    def get_binary_callgraph(self, binary_id: int):
        p_callgraph = self.get_binary(binary_id, [f'callgraph{self.field_suffix}'])
        callgraph = pickle.loads(p_callgraph[0][0])
        return callgraph

    def get_or_insert_func(self, binary_id, vaddr):
        query = 'SELECT func_id FROM binary_functions b WHERE binary_id = %s AND vaddr = %s'
        res = self._get_query_results(query, (binary_id, vaddr))
        if len(res) == 0:
            query = 'INSERT INTO binary_functions (binary_id, vaddr) VALUES (%s, %s)'
            self._update_db(query, (binary_id, vaddr))
            return self.get_or_insert_func(binary_id, vaddr)
        elif len(res) == 1:
            return res[0][0]
        else:
            raise RuntimeError(f'More than one binary with {binary_id=}, {vaddr=} found!')

    def get_funcs(self, func_ids: list[int], fields: list[str]) -> dict:
        query = f'SELECT func_id, {", ".join(fields)} FROM binary_functions WHERE func_id IN %s'
        rows = self._get_query_results(query, (tuple(func_ids),))
        return {row[0]: row[1:] for row in rows}

    def get_func_embeddings(self, func_ids: list[int], device: str = None):
        p_embeddings = self.get_funcs(func_ids, [f'pretrain_{self.model_name}{self.field_suffix}'])
        if device:
            embeddings = {func_id: pickle.loads(p_embedding[0]).to(device) for func_id, p_embedding in p_embeddings.items()}
        else:
            embeddings = {func_id: pickle.loads(p_embedding[0]) for func_id, p_embedding in p_embeddings.items()}
        return embeddings

    def get_func_position(self, func_id: int):
        func_list = self.get_funcs([func_id], ['binary_id', 'vaddr'])[func_id]
        func_dict = {'binary_id': func_list[0], 'vaddr': func_list[1]}
        return func_dict

    def get_binary_funcs(self, binary_id: int, fields: list[str], vaddrs: list[int] = None):
        query = f'SELECT {", ".join(fields)} FROM binary_functions WHERE {binary_id=}'
        if vaddrs:
            query += ' AND vaddr IN %s'
            return self._get_query_results(query, (tuple(vaddrs),))
        return self._get_query_results(query)

    def add_table_column(self, table: str, column: str, column_type: str):
        query = f'ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {column_type}'
        self._update_db(query)

    def _update_entry(self, table: str, id_field: str, entry_id: int, values: dict):
        assignments = ', '.join([f'{field}=%s' for field in values.keys()])
        query = f'UPDATE {table} SET {assignments} WHERE {id_field} = %s'
        self._update_db(query, (*values.values(), entry_id))

    def update_binary(self, entry_id: int, values: dict):
        self._update_entry('binaries', 'binary_id', entry_id, values)

    def update_func(self, entry_id: int, values: dict):
        self._update_entry('binary_functions', 'func_id', entry_id, values)

    def update_bcsd_pair(self, entry_id: int, values: dict):
        self._update_entry(f'bcsd_dataset{self.field_suffix}', 'pair_id', entry_id, values)

    def _get_query_results(self, query, query_vars=None):
        self.cursor.execute(query, query_vars)
        return self.cursor.fetchall()

    def _update_db(self, query, query_vars=None):
        self.cursor.execute(query, query_vars)
        self.conn.commit()

    def insert_bscd_pair(self,
                         func_id_first: int,
                         func_id_second: int,
                         binary_name: str,
                         func_name: str,
                         dataset_split: str,
                         commit: bool = True):
        table_name = f'bcsd_dataset{self.field_suffix}'
        query = (f'INSERT INTO {table_name} (func_id_first, func_id_second, binary_name, func_name, dataset_split)'
                 f' VALUES (%s, %s, %s, %s, %s)')
        self.cursor.execute(query, (func_id_first, func_id_second, binary_name, func_name, dataset_split))
        if commit:
            self.conn.commit()

    def get_bcsd_pair(self, pair_id: int, fields: list[str]):
        query = f'SELECT {", ".join(fields)} FROM bcsd_dataset{self.field_suffix} WHERE {pair_id=}'
        return self._get_query_results(query)[0]

    def get_bcsd_split_pair(self, split: str, split_id: int, call_depth: int):
        fields = ['pair_id', 'func_id_first', 'func_id_second']
        if call_depth > 0:
            fields.extend([f'subgraph{call_depth}_first', f'subgraph{call_depth}_second'])
        query = (f'SELECT {", ".join(fields)} FROM bcsd_dataset{self.field_suffix}'
                 f' WHERE dataset_split = %s AND {split_id=}')
        row = self._get_query_results(query, (split,))[0]
        func_pair = (
            {'pair_id': row[0], 'func_id': row[1], 'subgraph': pickle.loads(row[3]) if call_depth > 0 else None},
            {'pair_id': row[0], 'func_id': row[2], 'subgraph': pickle.loads(row[4]) if call_depth > 0 else None},
        )
        return func_pair

    def get_bcsd_dataset(self, split: str, call_depth: int):
        query = (f'SELECT func_id_first, subgraph{call_depth}_first, func_id_second, subgraph{call_depth}_second'
                 f' FROM bcsd_dataset{self.field_suffix} WHERE dataset_split = %s')
        dataset_rows = self._get_query_results(query, (split,))
        dataset_tuples = [
            (
                {'func_id': row[0], 'subgraph': pickle.loads(row[1])},
                {'func_id': row[2], 'subgraph': pickle.loads(row[3])},
            )
            for row in dataset_rows
        ]
        return dataset_tuples

    def get_bcsd_dataset_size(self, split: str):
        query = f'SELECT COUNT(*) FROM bcsd_dataset{self.field_suffix} WHERE dataset_split = %s'
        return self._get_query_results(query, (split,))[0][0]

    def get_table_size(self, table: str):
        return self._get_query_results(f'SELECT COUNT(*) FROM {table}')[0][0]
