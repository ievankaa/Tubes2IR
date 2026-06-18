# Cranfield Dataset Files

Folder ini memakai Cranfield 1400 collection sebagai dataset standar Information Retrieval.

Sumber dataset mentah:
- `raw_cranfield/cran.all.1400`: 1,400 abstrak ilmiah aerodinamika.
- `raw_cranfield/cran.qry`: 225 query.
- `raw_cranfield/cranqrel`: relevance judgment asli Cranfield.

File CSV hasil konversi (setelah run prepare_cranfield.py):
- `documents.csv`: dokumen untuk indexing.
- `queries.csv`: query uji. Kolom `query_id` memakai urutan 1..225 agar cocok dengan qrels; `original_query_id` menyimpan ID asli dari file `.I`.
- `qrels.csv`: binary relevance judgment. Grade asli > 0 dikonversi menjadi relevan (`1`), sedangkan grade `-1` dikonversi menjadi tidak relevan (`0`).