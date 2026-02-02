"""

Code for: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

---

Portions of this file are derived from jTrans

Copyright (c) 2022 VUL337 Group

Licensed under the MIT License. See LICENSE-MIT-jTrans.txt

"""

import idautils
import idaapi
import idc
import json
import ida_auto
import networkx as nx

from ida_datasets import process_asm  # Download at https://github.com/Hustcw/CLAP/blob/main/scripts/process_asm.py


class GeneralPreproc:
    def __init__(self, func_names_path, call_graph_path):
        self.func_names_path = func_names_path
        self.call_graph_path = call_graph_path

    def run(self):
        self.export_func_names()
        self.export_call_graph()

    def export_func_names(self):
        func_list = idautils.Functions()
        func_names = dict()
        for func_ea in func_list:
            func_name = idc.get_func_name(func_ea)
            func_names[int(func_ea)] = func_name
        json.dump(func_names, open(self.func_names_path, 'w'))

    def export_call_graph(self):
        # Ambiguous names would be possible if lib functions were included and could cause issues when processing
        idc.gen_simple_call_chart(self.call_graph_path, 'callgraph', idc.CHART_GEN_GDL + idc.CHART_NOLIBFUNCS)


class ClapPreproc:
    def __init__(self, asm_path):
        self.asm_path = asm_path

    def run(self):
        func_list = idautils.Functions()
        asm = dict()
        for func_ea in func_list:
            func_asm = process_asm.get_assembly_by_ea(func_ea)
            asm[int(func_ea)] = func_asm
        json.dump(asm, open(self.asm_path, 'w'))


class JTransPreproc:
    def __init__(self, asm_path):
        self.asm_path = asm_path
        self.max_len = 512

    def run(self):
        func_list = idautils.Functions()
        func_str = dict()
        for func_ea in func_list:
            cfg = self.get_cfg(func_ea)
            func_str[int(func_ea)] = self.gen_funcstr(cfg, True)
        json.dump(func_str, open(self.asm_path, 'w'))

    # Taken from https://github.com/vul337/jTrans/blob/main/datautils/process.py
    # The other code in BinaryData incl. Binarybase (https://github.com/vul337/jTrans/blob/main/datautils/util/base.py)
    # is not relevant in our case, as we implement our own binary (pre-)processing for all models we consider.
    def get_cfg(self, func):

        def get_attr(block, func_addr_set):
            asm,raw=[],b""
            curr_addr = block.start_ea
            if curr_addr not in func_addr_set:
                return -1
            # print(f"[*] cur: {hex(curr_addr)}, block_end: {hex(block.end_ea)}")
            while curr_addr <= block.end_ea:
                asm.append(idc.GetDisasm(curr_addr))
                raw+=idc.get_bytes(curr_addr, idc.get_item_size(curr_addr))
                curr_addr = idc.next_head(curr_addr, block.end_ea)
            return asm, raw

        nx_graph = nx.DiGraph()
        flowchart = idaapi.FlowChart(idaapi.get_func(func), flags=idaapi.FC_PREDS)
        func_addr_set = set([addr for addr in idautils.FuncItems(func)])
        for block in flowchart:
            # Make sure all nodes are added (including edge-less nodes)
            attr = get_attr(block, func_addr_set)
            if attr == -1:
                continue
            nx_graph.add_node(block.start_ea, asm=attr[0], raw=attr[1])
            # print(f"[*] bb: {hex(block.start_ea)}, asm: {attr[0]}")
            for pred in block.preds():
                if pred.start_ea not in func_addr_set:
                    continue
                nx_graph.add_edge(pred.start_ea, block.start_ea)
            for succ in block.succs():
                if succ.start_ea not in func_addr_set:
                    continue
                nx_graph.add_edge(block.start_ea, succ.start_ea)
        return nx_graph

    # Taken from https://github.com/vul337/jTrans/blob/main/data.py
    def gen_funcstr(self, cfg, convert_jump):
        # cfg = f[3]
        # print(hex(f[0]))
        bb_ls, code_lst, map_id = [], [], {}
        for bb in cfg.nodes:
            bb_ls.append(bb)
        bb_ls.sort()
        for bx in range(len(bb_ls)):
            bb = bb_ls[bx]
            asm = cfg.nodes[bb]['asm']
            map_id[bb] = len(code_lst)
            for code in asm:
                operator, operand1, operand2, operand3, annotation = self.parse_asm(code)
                code_lst.append(operator)
                if operand1 != None:
                    code_lst.append(operand1)
                if operand2 != None:
                    code_lst.append(operand2)
                if operand3 != None:
                    code_lst.append(operand3)
        for c in range(len(code_lst)):
            op = code_lst[c]
            if op.startswith('hex_'):
                jumpaddr = int(op[4:], base=16)
                if map_id.get(jumpaddr):
                    jumpid = map_id[jumpaddr]
                    if jumpid < self.max_len:
                        code_lst[c] = 'JUMP_ADDR_{}'.format(jumpid)
                    else:
                        code_lst[c] = 'JUMP_ADDR_EXCEEDED'
                else:
                    code_lst[c] = 'UNK_JUMP_ADDR'
                if not convert_jump:
                    code_lst[c] = 'CONST'
        func_str = ' '.join(code_lst)
        return func_str

    # Taken from https://github.com/vul337/jTrans/blob/main/readidadata.py
    def parse_operand(self, operator, location, operand1):
        operand1 = operand1.strip(' ')
        operand1 = operand1.replace('ptr ', '')
        operand1 = operand1.replace('offset ', '')
        operand1 = operand1.replace('xmmword ', '')
        operand1 = operand1.replace('dword ', '')
        operand1 = operand1.replace('qword ', '')
        operand1 = operand1.replace('word ', '')
        operand1 = operand1.replace('byte ', '')
        operand1 = operand1.replace('short ', '')
        operand1 = operand1.replace('-', '+')

        if operand1[0:3] == 'cs:':
            operand1 = 'cs:xxx'
            return operand1
        if operand1[0:3] == 'ss:':
            operand1 = 'ss:xxx'
            return operand1
        if operand1[0:3] == 'fs:':
            operand1 = 'fs:xxx'
            return operand1
        if operand1[0:3] == 'ds:':
            operand1 = 'ds:xxx'
            return operand1
        if operand1[0:3] == 'es:':
            operand1 = 'es:xxx'
            return operand1
        if operand1[0:3] == 'gs:':
            operand1 = 'gs:xxx'
            return operand1
        if operator[0] == 'j' and not self.isregister(operand1):
            if operand1[0:4] == 'loc_' or operand1[0:7] == 'locret_' or operand1[0:4] == 'sub_':
                operand1 = 'hex_' + operand1[operand1.find('_') + 1:]
                return operand1
            else:
                # print("JUMP ",operand1)
                operand1 = 'UNK_ADDR'
                return operand1

        if operand1[0:4] == 'loc_':
            operand1 = 'loc_xxx'
            return operand1
        if operand1[0:4] == 'off_':
            operand1 = 'off_xxx'
            return operand1
        if operand1[0:4] == 'unk_':
            operand1 = 'unk_xxx'
            return operand1
        if operand1[0:6] == 'locret':
            operand1 = 'locretxxx'
            return operand1
        if operand1[0:4] == 'sub_':
            operand1 = 'sub_xxx'
            return operand1
        if operand1[0:4] == 'arg_':
            operand1 = 'arg_xxx'
            return operand1
        if operand1[0:4] == 'def_':
            operand1 = 'def_xxx'
            return operand1
        if operand1[0:4] == 'var_':
            operand1 = 'var_xxx'
            return operand1
        if operand1[0] == '(' and operand1[-1] == ')':
            operand1 = 'CONST'
            return operand1
        if operator == 'lea' and location == 2:
            if not self.ishexnumber(operand1) and not self.isaddr(operand1):  # handle some address constants
                operand1 = 'GLOBAL_VAR'
                return operand1

        if operator == 'call' and location == 1:
            if len(operand1) > 3:
                operand1 = 'callfunc_xxx'
                return operand1

        if operator == 'extrn':
            operand1 = 'extrn_xxx'
            return operand1
        if self.ishexnumber(operand1):
            operand1 = 'CONST'
            return operand1
        elif self.ispurenumber(operand1):
            operand1 = 'CONST'
            return operand1
        if self.isaddr(operand1):
            params = operand1[1:-1].split('+')
            for i in range(len(params)):
                if self.ishexnumber(params[i]):
                    params[i] = 'CONST'
                elif self.ispurenumber(params[i]):
                    params[i] = 'CONST'
                elif params[i][0:4] == 'var_':
                    params[i] = 'var_xxx'
                elif params[i][0:4] == 'arg_':
                    params[i] = 'arg_xxx'
                elif not self.isregister(params[i]):
                    if params[i].find('*') == -1:
                        params[i] = 'CONST_VAR'
            s1 = '+'
            operand1 = '[' + s1.join(params) + ']'
            return operand1

        if not self.isregister(operand1) and len(operand1) > 4:
            operand1 = 'CONST'
            return operand1
        return operand1

    # Taken from https://github.com/vul337/jTrans/blob/main/readidadata.py
    def parse_asm(self, code):  # handle ida code to better quality code for NLP model
        annotation = None
        operator, operand = None, None
        operand1, operand2, operand3 = None, None, None
        if code.find(';') != -1:
            id = code.find(';')
            annotation = code[id + 1:]
            code = code[0:id]
        if code.find(' ') != -1:
            id = code.find(' ')
            operand = code[id + 1:]
            operator = code[0:id]
        else:
            operator = code
        if operand != None:
            if operand.find(',') != -1:
                strs = operand.split(',')
                if len(strs) == 2:
                    operand1, operand2 = strs[0], strs[1]
                else:
                    operand1, operand2, operand3 = strs[0], strs[1], strs[2]
            else:
                operand1 = operand
                operand2 = None
        if operand1 != None:
            operand1 = self.parse_operand(operator, 1, operand1)
        if operand2 != None:
            operand2 = self.parse_operand(operator, 2, operand2)
        if operand3 != None:
            operand3 = self.parse_operand(operator, 3, operand3)
        return operator, operand1, operand2, operand3, annotation

    # Taken from https://github.com/vul337/jTrans/blob/main/readidadata.py
    def isregister(self, x):
        registers = ['rax', 'rbx', 'rcx', 'rdx', 'esi', 'edi', 'rbp', 'rsp', 'r8', 'r9', 'r10', 'r11', 'r12', 'r13',
                     'r14', 'r15']
        return x in registers

    # Taken from https://github.com/vul337/jTrans/blob/main/readidadata.py
    def ispurenumber(self, number):
        if len(number) == 1 and str.isdigit(number):
            return True
        return False

    # Taken from https://github.com/vul337/jTrans/blob/main/readidadata.py
    def isaddr(self, number):
        return number[0] == '[' and number[-1] == ']'

    # Taken from https://github.com/vul337/jTrans/blob/main/readidadata.py
    def ishexnumber(self, number):
        if number[-1] == 'h':
            for i in range(len(number) - 1):
                if str.isdigit(number[i]) or (number[i] >= 'A' and number[i] <= 'F'):
                    continue
                else:
                    return False
        else:
            return False
        return True


if __name__ == '__main__':
    ida_auto.auto_wait()
    binary_abs_path = idc.get_input_file_path()
    general_preproc = GeneralPreproc(func_names_path=binary_abs_path+'.func_names.json',
                                     call_graph_path=binary_abs_path+'.gdl')
    general_preproc.run()
    clap_preproc = ClapPreproc(asm_path=binary_abs_path+'.clap_asm.json')
    clap_preproc.run()
    jtrans_preproc = JTransPreproc(asm_path=binary_abs_path+'.jtrans_asm.json')
    jtrans_preproc.run()
    idc.qexit(0)
