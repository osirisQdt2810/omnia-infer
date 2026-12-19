# The sound-alike table

`sound_alikes_en.tsv.gz` lists, for each English word, the words that sound like it (one
`word<TAB>neighbour neighbour ...` line per word). `GET /v1/audio/neighbours` reads it.
`scripts/build/sound_alikes.py` builds it, and its docstring says how.

It is derived from two sources:

- **The CMU Pronouncing Dictionary** (cmudict), Copyright (C) 1993-2015 Carnegie Mellon
  University, under a BSD-2-Clause licence: <https://github.com/cmusphinx/cmudict>. The
  pronunciations come from the pinned copy the phoneme recognisers also fetch.
- **wordfreq** 3.1.1, by Robyn Speer: <https://github.com/rspeer/wordfreq>. Its word frequencies
  are under the Creative Commons Attribution-ShareAlike 4.0 licence; they rank the neighbours.
  wordfreq's own sources include Google Books Ngrams, used under its terms.

The table itself is therefore under the **Creative Commons Attribution-ShareAlike 4.0
International** licence (<https://creativecommons.org/licenses/by-sa/4.0/>), apart from the rest
of this repository's code (MIT). Anything derived from the table must carry the same licence
and this attribution.
