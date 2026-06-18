# Probabilistic Information Retrieval from Scratch

Project ini mengimplementasikan model probabilistik Information Retrieval dari nol:

1. Binary Independence Model (BIM)
2. Two-Poisson Model
3. Okapi BM25
4. BM10

Algoritma indexing, scoring, dan retrieval dibuat menggunakan struktur data dasar Python (`dict`, `list`, `set`) dan operasi matematika dasar. Project ini tidak memakai Apache Lucene, Elasticsearch, Solr, Whoosh, PyTerrier, `rank_bm25`, atau full-text search database.

## Struktur Folder
probabilistic_ir_project/
|-- data/
|   |-- documents.csv
|   |-- queries.csv
|   |-- qrels.csv
|   |-- prepare_cranfield.py
|   |-- README_Cranfield.md
|   `-- raw_cranfield/
|       |-- cran.all.1400
|       |-- cran.qry
|       `-- cranqrel
|-- docs/
|   |-- Tugas_IR_Model_Probabilistik.pdf
|   `-- evaluation_chart.png
|-- results/
|   |-- evaluation_summary.csv
|   `-- rankings/
|       |-- ranking_bim.csv
|       |-- ranking_two_poisson.csv
|       |-- ranking_bm25.csv
|       `-- ranking_bm10.csv
|-- src/
|   |-- preprocessing.py
|   |-- indexing.py
|   |-- evaluation.py
|   |-- main.py
|   `-- models/
|       |-- bim.py
|       |-- two_poisson.py
|       |-- bm25.py
|       `-- bm10.py
|-- laporan.docx
|-- laporan_revisi.docx
`-- README.md


## Dataset
Dataset yang digunakan adalah subset standar Cranfield 1400 collection.

Konfigurasi default project:
- 200 dokumen pertama dari Cranfield.
- 10 query Cranfield yang memiliki relevance judgment di dalam subset dokumen tersebut.
- 55 baris relevance judgment.
- Dokumen berbahasa Inggris.

File mentah Cranfield disimpan di `data/raw_cranfield/`, sedangkan file CSV hasil konversi disimpan di:
data/documents.csv
data/queries.csv
data/qrels.csv


Catatan: file `cran.qry` menyimpan query dengan ID asli seperti `001`, `002`, `004`, dan seterusnya. File `cranqrel` memakai ID query berurutan 1 sampai 225. Karena itu, `queries.csv` memiliki dua kolom ID:
- `query_id`: ID urutan yang dipakai untuk mencocokkan qrels.
- `original_query_id`: ID asli dari file Cranfield.

Untuk membuat ulang CSV dari file mentah Cranfield:
cd data
python prepare_cranfield.py --num_docs 200 --num_queries 10

Untuk mencoba full Cranfield:
cd data
python prepare_cranfield.py --num_docs 1400 --num_queries 225

Setelah mengubah dataset, jalankan ulang program dari folder root project.

## Cara Menjalankan
Dari folder root project:
python -m src.main --model all --top_k 10

Menjalankan satu model:
python -m src.main --model bm25 --top_k 10
python -m src.main --model bim --top_k 10
python -m src.main --model two_poisson --top_k 10
python -m src.main --model bm10 --top_k 10

Menjalankan query bebas:
python -m src.main --model all --query "aeroelastic models high speed aircraft" --top_k 10

Mengubah parameter BM25:
python -m src.main --model bm25 --k1 1.5 --b 0.75 --top_k 10

## Preprocessing dan Indexing
Pipeline preprocessing:

1. Lowercasing
2. Tokenization menggunakan regex
3. Stopword removal
4. Rule-based stemming sederhana
5. Pembuatan token list untuk dokumen dan query

Inverted index menyimpan:
- `tf(t,d)`: frekuensi term `t` pada dokumen `d`
- `df(t)`: jumlah dokumen yang memuat term `t`
- `doc_length(d)`: panjang dokumen setelah preprocessing
- `avgdl`: rata-rata panjang dokumen
- `collection_frequency(t)`: total kemunculan term dalam koleksi

## Formula Model
### 1. Binary Independence Model (BIM)
BIM memakai representasi biner: term dianggap ada atau tidak ada pada dokumen. Implementasi utama memakai skenario tanpa relevance judgment untuk scoring:
p_t = 0.5
u_t = df_t / N
RSV(d, q) = sum_{t in q and t in d} log(p_t / u_t)
          = sum_{t in q and t in d} log(0.5N / df_t)


### 2. Two-Poisson Model
Two-Poisson mengasumsikan frekuensi term berasal dari campuran dua distribusi Poisson:
P(tf) = pi * Poisson(tf | lambda_elite) + (1 - pi) * Poisson(tf | lambda_non_elite)

Parameter `lambda_elite`, `lambda_non_elite`, dan `pi` diestimasi dengan algoritma EM sederhana untuk setiap query term.

Skor dokumen dihitung dengan log-likelihood ratio:
score(d, q) = sum_{t in q} log(P(tf_td | lambda_elite) / P(tf_td | lambda_non_elite))

### 3. BM25
BM25 menggunakan term frequency saturation dan normalisasi panjang dokumen:
score(d, q) = sum_{t in q} IDF(t) * ((tf_td * (k1 + 1)) / (tf_td + k1 * (1 - b + b * dl / avgdl)))
IDF(t) = log(1 + (N - df_t + 0.5) / (df_t + 0.5))

Default parameter:
k1 = 1.5
b = 0.75

### 4. BM10
BM10 diimplementasikan sebagai varian keluarga BM tanpa normalisasi panjang dokumen, yaitu BM25 dengan `b = 0`:
score(d, q) = sum_{t in q} IDF(t) * ((tf_td * (k1 + 1)) / (tf_td + k1))

Dengan demikian, BM10 dapat dibandingkan langsung dengan BM25 untuk melihat pengaruh document length normalization.

## Evaluasi
Metrik evaluasi yang dihitung:
- Precision@10
- Recall@10
- Mean Average Precision (MAP)
- Mean Reciprocal Rank (MRR)
- nDCG@10

Output ranking tiap model tersimpan di:
results/rankings/ranking_bim.csv
results/rankings/ranking_two_poisson.csv
results/rankings/ranking_bm25.csv
results/rankings/ranking_bm10.csv

Ringkasan evaluasi tersimpan di:
results/evaluation_summary.csv

## Catatan Pengumpulan
File `laporan.docx` harus disave menjadi pdf dulu
Sebelum dikumpulkan ke MS Teams, kelompok tetap perlu:
1. Mengisi nama dan NIM anggota pada laporan revisi.
2. Mengisi link kode sumber dan link video screencast.
3. Mengekspor laporan revisi ke PDF.
4. Merekam video screencast maksimal 15 menit dengan voice-over ketiga anggota.
5. Memastikan file ZIP tidak menyertakan `__pycache__` atau file cache lokal.
