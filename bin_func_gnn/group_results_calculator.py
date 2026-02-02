"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from group_results_db import GroupResultsDB

GROUP_OPTIONS = ['is_namespace_label', 'label', 'is_name_mangled', 'func_similarity', 'compileopt', 'nodes_bits', 'instrs_bits', 'is_likely_isomorphic', 'top_callee_similarity']
BACKBONE_OPTIONS = ['clap', 'jtrans', 'random']
TASK_OPTIONS = ['bcsd', 'xfl', 'cod']

NAMESPACE_LABELS = ['25519', 'adms', 'aes', 'ai', 'al', 'amr', 'ap', 'api', 'applet', 'audio', 'bpf', 'bt', 'cairo', 'carla', 'cl', 'cli', 'com', 'core', 'crc', 'crt', 'crypt', 'curl', 'curses', 'db', 'dbus', 'debug', 'des', 'dh', 'dl', 'dom', 'ec', 'edtls', 'efl', 'fcitx', 'fft', 'fs', 'ft', 'gegl', 'gf', 'gfx', 'git', 'gks', 'gl', 'glfw', 'gnu', 'go', 'gpu', 'graphics', 'gs', 'gst', 'gui', 'hmac', 'hs', 'html', 'http', 'hw', 'imap', 'io', 'ip', 'iso', 'java', 'jit', 'jni', 'jpeg', 'js', 'json', 'kernel', 'la', 'lex', 'lib', 'lsm', 'lua', 'lzma', 'mate', 'math', 'md', 'mime', 'mirage', 'module', 'mpi', 'mpz', 'my', 'net', 'network', 'ngx', 'nimf', 'nv', 'onion', 'os', 'pg', 'platform', 'png', 'pocl', 'proj', 'psa', 'py', 'python', 'pyvtk', 'pyx', 'qt', 'rb', 'rpc', 'rsa', 'rtp', 'sage', 'sane', 'scsi', 'sh', 'sha', 'so', 'socket', 'socks', 'sql', 'ssh', 'ssl', 'std', 'sys', 'system', 'tcl', 'tcp', 'tex', 'tls', 'tty', 'ucs', 'udp', 'ui', 'unix', 'usb', 'utf', 'util', 'vfs', 'video', 'vtk', 'web', 'win', 'xdmf', 'xml', 'xmpp', 'zebra', 'zfp']
OTHER_LABELS = ['', '10', '11', '12', '16', '25', '256', '32', '64', 'able', 'abstract', 'access', 'account', 'action', 'activate', 'active', 'actor', 'add', 'addr', 'address', 'adjust', 'after', 'algorithm', 'all', 'alloc', 'allocate', 'alpha', 'amp', 'and', 'angle', 'any', 'append', 'application', 'apply', 'arb', 'area', 'arg', 'array', 'arrays', 'as', 'assign', 'async', 'at', 'attach', 'attr', 'attribute', 'attributes', 'auth', 'auto', 'ax', 'axes', 'axis', 'back', 'background', 'bar', 'bare', 'base', 'basic', 'begin', 'bi', 'bin', 'binary', 'bind', 'bit', 'bits', 'block', 'body', 'boo', 'book', 'border', 'bound', 'bounds', 'box', 'buf', 'buffer', 'build', 'builder', 'button', 'by', 'byte', 'bytes', 'cache', 'cal', 'call', 'callback', 'camel', 'can', 'cancel', 'canvas', 'caption', 'capture', 'case', 'cast', 'cb', 'cccf', 'cell', 'cells', 'center', 'cert', 'cf', 'change', 'changed', 'channel', 'char', 'character', 'chart', 'chat', 'chck', 'check', 'child', 'chunk', 'cipher', 'circuit', 'city', 'class', 'clean', 'cleanup', 'clear', 'clicked', 'client', 'clip', 'clone', 'close', 'closure', 'cm', 'cmd', 'cmp', 'code', 'collection', 'color', 'colors', 'column', 'command', 'common', 'comp', 'compare', 'compile', 'complete', 'complex', 'component', 'composite', 'compress', 'compute', 'con', 'conf', 'config', 'conn', 'connect', 'connection', 'connectivity', 'cons', 'construct', 'constructor', 'contact', 'container', 'content', 'context', 'contour', 'control', 'controller', 'conv', 'convert', 'coordinates', 'copy', 'count', 'cp', 'cpy', 'create', 'ctl', 'ctx', 'cube', 'current', 'cursor', 'curve', 'custom', 'data', 'database', 'date', 'de', 'dec', 'decode', 'decoder', 'decompress', 'def', 'default', 'deflate', 'del', 'delay', 'delete', 'depth', 'description', 'descriptor', 'destroy', 'dev', 'device', 'devices', 'dialog', 'dict', 'diff', 'digest', 'dimension', 'dimensions', 'dino', 'dir', 'directory', 'disable', 'display', 'distance', 'div', 'do', 'dock', 'document', 'done', 'double', 'down', 'dp', 'draw', 'driver', 'drop', 'ds', 'dump', 'dup', 'dv', 'ed', 'edge', 'edges', 'edit', 'editor', 'ef', 'el', 'elem', 'element', 'elements', 'ell', 'empty', 'en', 'enable', 'enabled', 'enc', 'encode', 'encoder', 'encoding', 'encrypt', 'end', 'engine', 'entry', 'env', 'eq', 'equal', 'er', 'err', 'error', 'ev', 'eval', 'event', 'events', 'ex', 'exec', 'execute', 'exit', 'exp', 'expand', 'export', 'exporter', 'expr', 'ext', 'extension', 'extent', 'extract', 'factor', 'factory', 'fast', 'fd', 'feature', 'fetch', 'field', 'figure', 'file', 'filename', 'fill', 'filter', 'final', 'find', 'finish', 'fir', 'first', 'fixed', 'fl', 'flag', 'flags', 'float', 'fluid', 'flush', 'focus', 'folder', 'font', 'for', 'force', 'form', 'format', 'fp', 'frame', 'free', 'friend', 'from', 'full', 'func', 'function', 'fv', 'fw', 'game', 'gamma', 'ge', 'gen', 'generate', 'generator', 'generic', 'geo', 'geom', 'geometry', 'get', 'global', 'glyph', 'gradient', 'gram', 'graph', 'grid', 'group', 'handle', 'handler', 'has', 'hash', 'header', 'height', 'helper', 'hex', 'hide', 'hint', 'histogram', 'history', 'hook', 'host', 'hyper', 'ib', 'ic', 'icon', 'id', 'identifier', 'ids', 'if', 'im', 'image', 'impl', 'implicit', 'import', 'in', 'index', 'inflate', 'info', 'information', 'init', 'initialize', 'input', 'ins', 'insert', 'install', 'instance', 'int', 'integer', 'inter', 'interface', 'internal', 'interval', 'inv', 'is', 'item', 'iter', 'iterator', 'itv', 'iv', 'ize', 'izer', 'job', 'join', 'joint', 'joystick', 'key', 'keys', 'kill', 'label', 'last', 'layout', 'lean', 'left', 'legend', 'len', 'length', 'level', 'light', 'limit', 'lin', 'line', 'linear', 'lines', 'link', 'liquid', 'list', 'listener', 'lite', 'load', 'local', 'locale', 'location', 'locator', 'lock', 'log', 'long', 'lookup', 'loop', 'main', 'make', 'malloc', 'manager', 'map', 'mapper', 'mark', 'mask', 'master', 'match', 'material', 'matrix', 'max', 'maximum', 'mb', 'mc', 'med', 'media', 'mem', 'memory', 'menu', 'merge', 'mesh', 'message', 'messages', 'meta', 'metadata', 'method', 'mf', 'min', 'minimum', 'mk', 'mod', 'mode', 'model', 'modem', 'monitor', 'mouse', 'move', 'mp', 'ms', 'msg', 'mul', 'multi', 'mutex', 'mz', 'name', 'named', 'names', 'native', 'nc', 'new', 'newton', 'next', 'nf', 'no', 'node', 'nodes', 'non', 'normal', 'normalize', 'notes', 'notification', 'notify', 'ns', 'null', 'num', 'number', 'obj', 'object', 'oct', 'of', 'off', 'offset', 'ol', 'on', 'one', 'op', 'open', 'operation', 'opt', 'option', 'options', 'opts', 'or', 'order', 'out', 'output', 'pa', 'pack', 'packed', 'packet', 'pad', 'page', 'pair', 'panel', 'para', 'parallel', 'parameter', 'parameters', 'parent', 'parse', 'parser', 'part', 'pass', 'password', 'patch', 'path', 'pcm', 'peer', 'pending', 'pf', 'piece', 'pipeline', 'pixel', 'pk', 'pl', 'place', 'plane', 'play', 'player', 'plot', 'plugin', 'plugins', 'point', 'pointer', 'points', 'policy', 'poll', 'poly', 'pool', 'pop', 'port', 'pos', 'position', 'post', 'pow', 'pre', 'prefix', 'prepare', 'prime', 'primitive', 'print', 'pro', 'probe', 'proc', 'process', 'prof', 'profile', 'program', 'progress', 'prop', 'properties', 'property', 'protocol', 'provider', 'proxy', 'ps', 'ptr', 'push', 'put', 'quad', 'quadratic', 'quality', 'query', 'queue', 'radius', 'rams', 'rand', 'random', 'range', 'rate', 'raw', 'ray', 'rc', 'rd', 're', 'read', 'reader', 'real', 'realloc', 'record', 'red', 'ref', 'reference', 'refresh', 'reg', 'region', 'register', 'release', 'remove', 'render', 'replace', 'reply', 'report', 'req', 'request', 'res', 'reset', 'resize', 'resolve', 'resource', 'response', 'restore', 'result', 'retro', 'rg', 'rgb', 'rgba', 'right', 'ring', 'rings', 'rl', 'rm', 'root', 'route', 'row', 'rrrf', 'run', 'safe', 'sample', 'save', 'sc', 'scalar', 'scalars', 'scale', 'scan', 'scene', 'schema', 'screen', 'script', 'scroll', 'search', 'seed', 'seek', 'select', 'selected', 'selection', 'selector', 'self', 'send', 'sequence', 'serialize', 'server', 'service', 'session', 'set', 'settings', 'setup', 'sf', 'shade', 'shape', 'shift', 'short', 'show', 'shutdown', 'sig', 'sign', 'signal', 'simple', 'single', 'size', 'skip', 'slice', 'sm', 'snd', 'sort', 'sound', 'source', 'sp', 'space', 'spec', 'speed', 'sphere', 'spline', 'split', 'sq', 'src', 'stack', 'standard', 'stanza', 'start', 'stat', 'state', 'static', 'statistics', 'stats', 'status', 'step', 'stmt', 'stop', 'storage', 'store', 'str', 'strategy', 'stream', 'string', 'structure', 'structured', 'style', 'sub', 'summary', 'supported', 'surface', 'sv', 'swap', 'switch', 'sym', 'symbol', 'sync', 'tab', 'table', 'tag', 'target', 'task', 'term', 'test', 'text', 'texture', 'theme', 'thread', 'threshold', 'tile', 'time', 'timeout', 'timer', 'title', 'to', 'token', 'tool', 'tr', 'trace', 'tracer', 'track', 'trans', 'transform', 'tree', 'triangle', 'try', 'ts', 'type', 'typecast', 'uid', 'un', 'uni', 'unit', 'unlock', 'unpack', 'unpacked', 'unref', 'unset', 'unsigned', 'unstructured', 'unz', 'up', 'update', 'uri', 'url', 'usage', 'use', 'user', 'uv', 'va', 'val', 'valid', 'validate', 'value', 'values', 'var', 'variable', 'variant', 'vector', 'verify', 'version', 'vertex', 'view', 'virtual', 'visibility', 'volume', 'wait', 'wc', 'weapon', 'widget', 'width', 'window', 'with', 'word', 'world', 'wrap', 'write', 'writer', 'xs', 'xy', 'zero']


class GroupResultsCalculator:
    def __init__(self, model: str, groups: list[str], call_depth: int, backbone: str, task: str, stripped: bool,
                 dataset_split: str, print_only: bool):
        self.model = model
        self.groups = sorted(groups, key=GROUP_OPTIONS.index)
        self.call_depth = call_depth
        self.task = task
        self.stripped = stripped
        self.dataset_split = dataset_split
        self.print_only = print_only
        if backbone in BACKBONE_OPTIONS:
            self.backbone = backbone
        else:
            raise ValueError(f'{backbone=} not in {BACKBONE_OPTIONS}')
        self.db = GroupResultsDB(model_name=self.backbone, stripped=self.stripped)
        self.query_fields = [
            f'rank_first_{self.model}', f'rank_second_{self.model}',
            f'xfl_true_labels_{self.model}', f'xfl_pred_labels_{self.model}',
            f'cod_pred_{self.model}', 'func_name', 'compileopt_first', 'compileopt_second',
            f'subgraph{self.call_depth}_first_nodes', f'subgraph{self.call_depth}_second_nodes',
            f'subgraph{self.call_depth}_first_instrs', f'subgraph{self.call_depth}_second_instrs',
            f'subgraph{self.call_depth}_is_likely_isomorphic',
            f'subgraph{self.call_depth}_top_callee_similarity_{self.backbone}', f'func_similarity_{self.backbone}',
        ]


    def run(self):
        if self.task == 'bcsd':
            self.calculate_bcsd_results()
        elif self.task == 'xfl':
            self.calculate_xfl_results()
        elif self.task == 'cod':
            self.calculate_cod_results()
        else:
            raise ValueError(f'{self.task=} not in {TASK_OPTIONS}')

    def calculate_bcsd_results(self):
        query = f'SELECT {", ".join(self.query_fields)} FROM bcsd_dataset{self.db.field_suffix} WHERE dataset_split = %s'
        results = self.db._get_query_results(query, (self.dataset_split,))
        df = pd.DataFrame({
            'rank': [value for row in results for value in row[0:2]],
            'label': [row[2].split('_') if row[2] is not None else None for row in results for _ in range(2)],
            'is_name_mangled': [row[5].startswith('_Z') for row in results for _ in range(2)],
            # 'compileopt': [','.join(values) for row in results for values in (row[6:8], row[7:5:-1])],
            'compileopt': [','.join(sorted(row[6:8])) for row in results for _ in range(2)],
            'nodes_bits': [value.bit_length() for row in results for value in row[8:10]],
            'instrs_bits': [value.bit_length() for row in results for value in row[10:12]],
            'is_likely_isomorphic': [row[12] for row in results for _ in range(2)],
            'top_callee_similarity': [round(row[13], 1) if row[13] is not None else None for row in results for _ in range(2)],
            'func_similarity': [round(row[14], 1) if row[14] is not None else None for row in results for _ in range(2)],
        })
        if 'label' in self.groups or 'is_namespace_label' in self.groups:
            df = df.explode('label')
            df['is_namespace_label'] = df['label'].apply(is_namespace_label)  # might only make limited sense for BCSD
        grouped_df = df.groupby(self.groups)
        for group_values, group_df in grouped_df:
            recall = (group_df['rank'] == 1).mean()
            mrr = (1 / group_df['rank']).mean()
            group = {group_name: group_value.item() if isinstance(group_value, np.generic) else group_value
                     for group_name, group_value in zip(self.groups, group_values)}
            results = {'bcsd_recall': float(recall), 'bcsd_mrr': float(mrr)}
            self.record_group_results(group, len(group_df), results)

    def calculate_xfl_results(self):
        query = f"""SELECT {", ".join(self.query_fields)} FROM bcsd_dataset{self.db.field_suffix}
                    WHERE dataset_split = %s AND xfl_true_labels_{self.model} IS NOT NULL"""
        results = self.db._get_query_results(query, (self.dataset_split,))
        true_labels = [set(row[2].split('_')) for row in results]
        pred_labels = [set(row[3].split('_')) for row in results]
        label_space = set.union(*true_labels, *pred_labels)
        df = pd.DataFrame({
            'true_labels': true_labels,
            'pred_labels': pred_labels,
            'is_name_mangled': [row[5].startswith('_Z') for row in results],  # probably doesn't make sense for XFL
            'compileopt': [row[6] for row in results],
            'nodes_bits': [row[8].bit_length() for row in results],
            'instrs_bits': [row[10].bit_length() for row in results],
            'is_likely_isomorphic': [row[12] for row in results],  # probably doesn't make sense for XFL
            'top_callee_similarity': [round(row[13], 1) if row[13] is not None else None for row in results],  # probably doesn't make sense for XFL
            'func_similarity': [round(row[14], 1) if row[14] is not None else None for row in results],  # probably doesn't make sense for XFL
        })
        groups = [group for group in self.groups if group not in ['label', 'is_namespace_label']]
        grouped_df = df.groupby(groups) if len(groups) > 0 else [([], df)]
        for group_values, group_df in grouped_df:
            tp, fp, fn = 0, 0, 0
            namespace_tp, namespace_fp, namespace_fn = defaultdict(int), defaultdict(int), defaultdict(int)
            for label in label_space:
                tp += ((group_df['true_labels'].apply(lambda x: label in x)) & (group_df['pred_labels'].apply(lambda x: label in x))).sum()
                fp += ((group_df['true_labels'].apply(lambda x: label not in x)) & (group_df['pred_labels'].apply(lambda x: label in x))).sum()
                fn += ((group_df['true_labels'].apply(lambda x: label in x)) & (group_df['pred_labels'].apply(lambda x: label not in x))).sum()
                if 'label' in self.groups:
                    precision, recall, f1 = calc_precision_recall_f1score(tp, fp, fn)
                    group = {group_name: group_value.item() if isinstance(group_value, np.generic) else group_value
                             for group_name, group_value in zip(groups + ['label'], list(group_values) + [label])}
                    if 'is_namespace_label' in self.groups:
                        group['is_namespace_label'] = is_namespace_label(label)
                    results = {'xfl_precision': precision, 'xfl_recall': recall, 'xfl_f1': f1}
                    n_funcs = int(group_df['true_labels'].apply(lambda x: label in x).sum())
                    self.record_group_results(group, n_funcs, results)
                    tp, fp, fn = 0, 0, 0
                elif 'is_namespace_label' in self.groups:
                    namespace_tp[is_namespace_label(label)] += tp
                    namespace_fp[is_namespace_label(label)] += fp
                    namespace_fn[is_namespace_label(label)] += fn
                    tp, fp, fn = 0, 0, 0
            if 'label' not in self.groups:
                if 'is_namespace_label' in self.groups:
                    for namespace_label in namespace_tp.keys():
                        tp, fp, fn = namespace_tp[namespace_label], namespace_fp[namespace_label], namespace_fn[namespace_label]
                        precision, recall, f1 = calc_precision_recall_f1score(tp, fp, fn)
                        group = {group_name: group_value.item() if isinstance(group_value, np.generic) else group_value
                                 for group_name, group_value in zip(groups + ['is_namespace_label'], list(group_values) + [namespace_label])}
                        results = {'xfl_precision': precision, 'xfl_recall': recall, 'xfl_f1': f1}
                        n_funcs = int(group_df['true_labels'].apply(lambda x: sum(is_namespace_label(label) == namespace_label for label in x)).sum())
                        self.record_group_results(group, n_funcs, results)
                else:
                    precision, recall, f1 = calc_precision_recall_f1score(tp, fp, fn)
                    group = {group_name: group_value.item() if isinstance(group_value, np.generic) else group_value
                             for group_name, group_value in zip(self.groups, group_values)}
                    results = {'xfl_precision': precision, 'xfl_recall': recall, 'xfl_f1': f1}
                    self.record_group_results(group, len(group_df), results)

    def calculate_cod_results(self):
        query = f'SELECT {", ".join(self.query_fields)} FROM bcsd_dataset{self.db.field_suffix} WHERE dataset_split = %s'
        results = self.db._get_query_results(query, (self.dataset_split,))
        df = pd.DataFrame({
            'pred': [row[4] for row in results],
            'label': [row[2].split('_') if row[2] is not None else None for row in results],
            'is_name_mangled': [row[5].startswith('_Z') for row in results],
            'compileopt': [row[6] for row in results],
            'nodes_bits': [row[8].bit_length() for row in results],
            'instrs_bits': [row[10].bit_length() for row in results],
            'is_likely_isomorphic': [row[12] for row in results],  # probably doesn't make sense for COD
            'top_callee_similarity': [round(row[13], 1) if row[13] is not None else None for row in results],  # probably doesn't make sense for COD
            'func_similarity': [round(row[14], 1) if row[14] is not None else None for row in results],  # probably doesn't make sense for COD
        })
        if 'label' in self.groups or 'is_namespace_label' in self.groups:
            df = df.explode('label')
            df['is_namespace_label'] = df['label'].apply(is_namespace_label)  # might only make limited sense for COD
        groups = [group for group in self.groups if group != 'compileopt']
        grouped_df = df.groupby(groups) if len(groups) > 0 else [([], df)]
        for group_values, group_df in grouped_df:
            precisions, recalls, f1_scores = [], [], []  # calculating the macro-averaged metrics
            for compileopt_class in sorted(df['compileopt'].unique()):
                tp = ((group_df['compileopt'] == compileopt_class) & (group_df['pred'] == compileopt_class)).sum()
                fp = ((group_df['compileopt'] != compileopt_class) & (group_df['pred'] == compileopt_class)).sum()
                fn = ((group_df['compileopt'] == compileopt_class) & (group_df['pred'] != compileopt_class)).sum()
                tn = ((group_df['compileopt'] != compileopt_class) & (group_df['pred'] != compileopt_class)).sum()
                precision, recall, f1 = calc_precision_recall_f1score(tp, fp, fn)
                precisions.append(precision)
                recalls.append(recall)
                f1_scores.append(f1)
                if 'compileopt' in self.groups:
                    accuracy = (tp + tn) / (tp + fp + fn + tn)
                    group = {group_name: group_value.item() if isinstance(group_value, np.generic) else group_value
                             for group_name, group_value in zip(groups + ['compileopt'], list(group_values) + [compileopt_class])}
                    results = {'cod_accuracy': float(accuracy), 'cod_precision': precision, 'cod_recall': recall, 'cod_f1': f1}
                    self.record_group_results(group, int(group_df['compileopt'].apply(lambda x: compileopt_class in x).sum()), results)
            if 'compileopt' not in self.groups:
                accuracy = (group_df['compileopt'] == group_df['pred']).mean()
                precision = np.mean(precisions)
                recall = np.mean(recalls)
                f1 = np.mean(f1_scores)
                group = {group_name: group_value.item() if isinstance(group_value, np.generic) else group_value
                         for group_name, group_value in zip(self.groups, group_values)}
                results = {'cod_accuracy': float(accuracy), 'cod_precision': float(precision), 'cod_recall': float(recall), 'cod_f1': float(f1)}
                self.record_group_results(group, len(group_df), results)

    def record_group_results(self, group, n_funcs, results):
        if n_funcs < 1:  # can happen with XFL when grouping by label or is_namespace_label
            return
        values = {
            'model': self.model,
            'stripped': self.stripped,
            'dataset_split': self.dataset_split,
            'call_depth': self.call_depth,
            'groups': ','.join(self.groups),
            'n_funcs': n_funcs,
        }
        values.update(group)
        values.update(results)
        if self.print_only:
            print(values)
        else:
            self.db.insert_group_results(self.task, values)


def calc_precision_recall_f1score(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return float(precision), float(recall), float(f1_score)

def is_namespace_label(label):
    if label in NAMESPACE_LABELS:
        return True
    elif label in OTHER_LABELS:
        return False
    else:
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Computes model performance metrics grouped by function properties')
    parser.add_argument('--model', type=str, required=True)  # db_field
    parser.add_argument('--groups', nargs='+', choices=GROUP_OPTIONS, required=True)
    parser.add_argument('--call_depth', type=int, default=0)
    parser.add_argument('--backbone', type=str, choices=BACKBONE_OPTIONS, default='clap')
    parser.add_argument('--task', type=str, choices=TASK_OPTIONS, default='bcsd')
    parser.add_argument('--stripped', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dataset_split', type=str, default='test')
    parser.add_argument('--print_only', action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    group_results_calculator = GroupResultsCalculator(
        model=args.model,
        groups=args.groups,
        call_depth=args.call_depth,
        backbone=args.backbone,
        task=args.task,
        stripped=args.stripped,
        dataset_split=args.dataset_split,
        print_only=args.print_only
    )
    group_results_calculator.run()
