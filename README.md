# 🎵 Music Genre Classification

Dự án phân loại thể loại âm nhạc sử dụng các kỹ thuật Machine Learning truyền thống (SVM, Random Forest, KNN) kết hợp với trích xuất đặc trưng âm thanh bằng thư viện `librosa`.

---

## 📁 Cấu trúc dự án

```
music-genre-classification/
│
├── src/
│   ├── build_dataset.py      # Trích xuất features từ file âm thanh, tạo dataset CSV
│   └── train_models.py       # Huấn luyện mô hình và lưu kết quả
│
├── dataset/
│   ├── features.csv          # Features tập train
│   ├── validation_features.csv  # Features tập validation
│   └── test_features.csv     # Features tập test
│
├── models/
│   ├── SVM_model.pkl         # Mô hình SVM đã huấn luyện
│   ├── RandomForest_model.pkl
│   ├── KNN_model.pkl
│   └── scaler.pkl            # StandardScaler đã fit trên tập train
│
├── reports/
│   └── model_results.csv     # Kết quả đánh giá các mô hình
│
├── datademo/                 # Thư mục chứa file .wav để demo dự đoán
│
├── main.py                   # Script chạy dự đoán thể loại nhạc
├── requirements.txt
└── README.md
```

---

## ⚙️ Yêu cầu hệ thống

- Python 3.8+
- pip

---

## 🚀 Hướng dẫn cài đặt và chạy từ A–Z

### Bước 1: Clone repository

```bash
git clone https://github.com/Anhhphamne25/music-genre-classification.git
cd music-genre-classification
```

### Bước 2: Tạo môi trường ảo (khuyến nghị)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Bước 3: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

---

## 📂 Bước 4: Chuẩn bị dữ liệu

Tổ chức dữ liệu âm thanh theo cấu trúc thư mục sau:

```
data/
├── blues/
│   ├── blues.00001.wav
│   └── ...
├── classical/
│   └── ...
├── jazz/
│   └── ...
└── ...  (mỗi thư mục là 1 thể loại nhạc)

data_test/
├── test/
│   ├── blues/
│   ├── classical/
│   └── ...
└── validation/
    ├── blues/
    ├── classical/
    └── ...
```

> 💡 **Gợi ý:** Có thể sử dụng bộ dữ liệu [GTZAN Music Genre Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) từ Kaggle.

---

## 🛠️ Bước 5: Trích xuất đặc trưng (Build Dataset)

Script này sẽ đọc các file `.wav`, chia mỗi bài nhạc thành các đoạn 3 giây, rồi trích xuất **17 features** cho mỗi đoạn:

| Feature | Mô tả |
|---|---|
| MFCC (13 hệ số) | Mel-frequency cepstral coefficients |
| Spectral Centroid | Tần số trung tâm của phổ âm thanh |
| Spectral Bandwidth | Độ rộng băng tần của phổ |
| Zero Crossing Rate (ZCR) | Tốc độ tín hiệu đổi dấu |
| Tempo | Nhịp độ bài nhạc (BPM) |

```bash
cd src
python build_dataset.py
```

Sau khi chạy xong, thư mục `dataset/` sẽ có:
- `features.csv` — dữ liệu train
- `test_features.csv` — dữ liệu test
- `validation_features.csv` — dữ liệu validation

---

## 🤖 Bước 6: Huấn luyện mô hình (Train Models)

```bash
python train_models.py
```

Script này sẽ:
1. Load dữ liệu từ `dataset/`
2. Chuẩn hoá features bằng `StandardScaler` (fit trên tập train)
3. Huấn luyện 3 mô hình: **SVM**, **RandomForest**, **KNN**
4. Đánh giá trên tập validation và test
5. Lưu các mô hình vào `models/`
6. Lưu kết quả vào `reports/model_results.csv`

---

## 📊 Bước 7: Xem kết quả đánh giá

File `reports/model_results.csv` chứa kết quả so sánh các mô hình:

| Model | Validation Accuracy | Test Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| SVM | 42.07% | 42.73% | 41.62% | 42.73% | 41.89% |
| RandomForest | 40.60% | 36.27% | 36.31% | 36.27% | 35.91% |
| KNN | 39.40% | 34.07% | 35.09% | 34.07% | 34.34% |

> ✅ **SVM** là mô hình cho kết quả tốt nhất trong bộ ba mô hình hiện tại.

---

## 🎧 Bước 8: Dự đoán thể loại nhạc

### Dự đoán toàn bộ thư mục `datademo/`

Đặt các file `.wav` vào thư mục `datademo/`, sau đó chạy:

```bash
cd ..   # quay về thư mục gốc nếu đang ở trong src/
python main.py
```

### Kết quả đầu ra mẫu

```
==========================
File: sample.wav

Model: SVM
Segments: ['jazz', 'jazz', 'blues', 'jazz']
Final: jazz

Model: RandomForest
Segments: ['jazz', 'rock', 'jazz', 'jazz']
Final: jazz

Model: KNN
Segments: ['blues', 'jazz', 'jazz', 'jazz']
Final: jazz
```

> **Cách dự đoán:** Mỗi bài nhạc được chia thành các đoạn 3 giây. Mô hình dự đoán thể loại cho từng đoạn, sau đó **voting** (bình chọn đa số) để ra kết quả cuối cùng.

---

## 🔄 Tóm tắt quy trình

```
Dữ liệu âm thanh (.wav)
        │
        ▼
[build_dataset.py] — Trích xuất 17 features (MFCC, Centroid, BW, ZCR, Tempo)
        │
        ▼
  dataset/*.csv
        │
        ▼
[train_models.py] — Huấn luyện SVM / RandomForest / KNN
        │
        ▼
  models/*.pkl + reports/model_results.csv
        │
        ▼
[main.py] — Load model → dự đoán file .wav mới
        │
        ▼
  Kết quả thể loại nhạc 🎵
```

---

## 📦 Thư viện sử dụng

| Thư viện | Mục đích |
|---|---|
| `librosa` | Đọc và xử lý file âm thanh, trích xuất features |
| `numpy` | Tính toán ma trận, vector |
| `pandas` | Xử lý dữ liệu dạng bảng (CSV) |
| `scikit-learn` | Các mô hình ML, chuẩn hoá dữ liệu, đánh giá |
| `joblib` | Lưu/load mô hình đã huấn luyện |
| `soundfile` / `audioread` | Backend đọc file âm thanh cho librosa |
| `matplotlib` / `seaborn` | Visualisation (mở rộng) |

---

## 📌 Ghi chú

- Chỉ hỗ trợ file âm thanh định dạng **`.wav`**
- File âm thanh cần có thời lượng **tối thiểu 3 giây** để trích xuất được ít nhất 1 segment
- Mô hình được huấn luyện với `duration=30` giây đầu của mỗi file

---

## 👤 Tác giả

**Anhhphamne25** — [GitHub](https://github.com/Anhhphamne25)