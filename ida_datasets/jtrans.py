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

from transformers import BertModel, BertTokenizer, AutoConfig, AutoModel


# taken from https://github.com/vul337/jTrans/blob/main/eval_save.py
class BinBertModel(BertModel):
    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.config = config
        self.embeddings.position_embeddings=self.embeddings.word_embeddings


def get_tokenizer():
    return BertTokenizer.from_pretrained('../ida_datasets/models_pretrained/jTrans/jtrans_tokenizer/')


def get_model():
    return BinBertModel.from_pretrained('../ida_datasets/models_pretrained/jTrans/jTrans-finetune/')


def get_untrained_model():
    config = AutoConfig.from_pretrained('../ida_datasets/models_pretrained/jTrans/jTrans-finetune/')
    untrained_model = AutoModel.from_config(config)
    untrained_model.eval()
    return untrained_model
