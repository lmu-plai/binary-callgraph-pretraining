"""

This file was originally part of XFL and has been modified for use in: "Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context"

Copyright 2017-2024 by James Patrick-Evans, Moritz Dannehl, Tristan Benoit, and Johannes Kinder.
Modifications Copyright 2026 by Samuel Valenzuela and Johannes Kinder.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see https://www.gnu.org/licenses/.

"""

# Extracted and adapted relevant config from https://github.com/lmu-plai/xfl/blob/main/xfl-r/XFL/desyl.conf

class Config:
    class Analysis:
        THREAD_POOL_THREADS = 16

        class NLP:
            MAX_STR_LEN_BEFORE_SEQ_SPLIT = 12
            MIN_MAX_WORD_LEN = 4
            MIN_MAX_ABBR_LEN = 3
            MAX_WORD_LEN = 18

        nlp = NLP()

    analysis = Analysis()
