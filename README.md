# Rule-Based Named Entity Recognition (NER)

**Nhận dạng Thực thể có tên dựa trên Cấu trúc dữ liệu và Luật (Không sử dụng AI/ML)**

Dự án Bài tập lớn môn Cấu trúc dữ liệu & Giải thuật. Hệ thống này có khả năng trích xuất các thực thể có tên (Tên người, Địa điểm, Tổ chức, Thời gian, Liên hệ...) từ văn bản tiếng Việt thuần túy bằng cách áp dụng các Cấu trúc dữ liệu nâng cao (Trie, Aho-Corasick) kết hợp với các luật (Rule-based) và Biểu thức chính quy (Regex).

## 👥 Danh sách thành viên nhóm

| STT | Họ và Tên            | Mã Sinh Viên | Vai trò / Nhiệm vụ chính                                                                                                                                                           |
| :-: | :------------------- | :----------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | Nguyễn Thanh Duy     |   2410536    | **Data & Rules Builder:** Xây dựng tập từ điển, viết Regex nhận diện Email, Phone, Date, Time.                                                                                     |
|  2  | Hoàng Bùi Nghĩa Dũng |   2410585    | **Core DSA Engineer:** Cài đặt thuật toán Trie / Aho-Corasick để tìm kiếm chuỗi tốc độ cao.                                                                                        |
|  3  | Phạm Duy Mạnh        |   2414109    | **Core Engine & Tokenizer:** Tách token, nhận diện chữ hoa, cửa sổ ngữ cảnh và phối hợp toàn bộ pipeline (Regex → Dictionary → Context Rules → Conflict Resolution/Longest Match). |
|  4  | Đoàn Hiếu Minh       |   2412036    | **Pipeline, IO & Eval:** Ghép nối hệ thống (main.py), xử lý đọc/ghi file (JSON/TXT), viết test case, đo F1 và CLI.                                                                 |

## 🚀 Các tính năng chính (Features)

- **Nhận diện qua Từ điển (Dictionary-based):** Trích xuất Tên người (`PERSON`), Địa điểm (`LOCATION`), Tổ chức (`ORGANIZATION`).
- **Nhận diện qua Mẫu (Pattern-based):** Trích xuất Số điện thoại (`PHONE`), Email (`EMAIL`), Thời gian (`DATE`) bằng Regex.
- **Xử lý ngữ cảnh (Context Rules):** Sử dụng các từ chỉ báo (ví dụ: "Ông", "Thành phố", "Công ty") để dự đoán thực thể.
- **Tốc độ cao:** Khả năng duyệt văn bản và so khớp với hàng trăm ngàn từ khóa trong từ điển chỉ trong vài mili-giây nhờ CTDL tối ưu.

## 🧠 Các Cấu trúc dữ liệu & Giải thuật được áp dụng

Để thỏa mãn yêu cầu **không sử dụng Machine Learning**, dự án áp dụng các kỹ thuật sau:

1. **Trie (Cây tiền tố):** Cấu trúc dữ liệu cốt lõi để lưu trữ toàn bộ từ điển. Giúp giảm độ phức tạp tìm kiếm từ $O(N \times M)$ xuống $O(M)$ với $M$ là độ dài của từ cần tìm.
2. **Aho-Corasick Automaton (Nâng cao):** Giải thuật so khớp chuỗi đa mẫu (multi-pattern string search), giúp duyệt văn bản đúng 1 lần nhưng tìm được mọi thực thể có trong từ điển.
3. **Greedy Longest Match:** Thuật toán tham lam để giải quyết xung đột (Overlapping Entities). VD: Ưu tiên nhận diện "Đại học Bách Khoa" thay vì chỉ nhận diện "Đại học".
4. **Hash Set:** Xử lý tra cứu nhanh các stop-words hoặc các từ chỉ báo.

## 📂 Cấu trúc thư mục (Project Structure)

```text
NER_Project/
├── data/
│   ├── dictionaries/       # Các file .txt chứa dữ liệu từ điển
│   ├── input/              # Chứa các file văn bản cần xử lý
│   └── output/             # Chứa kết quả xuất ra (JSON)
├── src/
│   ├── data_structures/    # Cài đặt Trie, Aho-Corasick
│   ├── rules/              # Tập luật Regex và Context rules
│   ├── core/               # Engine chính (Tokenizer, Matcher)
│   └── utils/              # Đọc/ghi file, in ấn kết quả
├── tests/                  # Chứa các file test để đo độ chính xác
├── main.py                 # File thực thi chính của chương trình
└── README.md               # Tài liệu dự án (File này)
```

## ⚙️ Hướng dẫn cài đặt và Cấu hình

**Yêu cầu hệ thống:** Python 3.8 trở lên (hoặc[Tên ngôn ngữ nhóm dùng]). Không cần cài đặt các thư viện AI nặng như `Spacy` hay `Transformers`.

**Bước 1:** Clone repository về máy

```bash
git clone https://github.com/manhphamduy13/NER.git
cd NER_Project
```

**Bước 2:** Đảm bảo dữ liệu từ điển đã có trong thư mục `data/dictionaries/` (persons.txt, locations.txt, organizations.txt, persons_name_parts.txt, persons_surname.txt).

**Bước 3:** Chạy chương trình

```bash
python main.py
```

## 💻 Hướng dẫn sử dụng (Usage)

Trong file `main.py`, bạn có thể thay đổi đường dẫn đến file văn bản cần nhận diện:

```python
from src.core.ner_engine import NEREngine

# Khởi tạo engine (Tự động load Trie và Rules)
engine = NEREngine()

# Chuỗi văn bản đầu vào
text = "Sáng ngày 15/08/2023, ông Phạm Nhật Vượng đại diện Vingroup đã có mặt tại Hà Nội."

# Thực hiện trích xuất
results = engine.extract(text)

# Hiển thị kết quả
for entity in results:
    print(f"Thực thể: {entity['word']} | Loại: {entity['label']} | Vị trí: {entity['start']}-{entity['end']}")
```

**Kết quả đầu ra dự kiến:**

```json[
  {
    "word": "thứ Hai",
    "label": "DATE",
    "start": 5,
    "end": 12,
    "source": "regex",
    "score": 1.0
  },
  {
    "word": "ngày 12/08/2024",
    "label": "DATE",
    "start": 14,
    "end": 29,
    "source": "regex",
    "score": 1.0
  },
  {
    "word": "thành phố Long Xuyên",
    "label": "LOCATION",
    "start": 82,
    "end": 102,
    "source": "dict",
    "score": 1.0
  },
  {
    "word": "Vietnam Airlines",
    "label": "ORGANIZATION",
    "start": 496,
    "end": 512,
    "source": "dict",
    "score": 1.0
  }
]
```

## 📈 Đánh giá & Cải thiện trong tương lai (Future Works)

- Tính điểm Precision, Recall và F1-score trên tập dữ liệu lớn.
- Xây dựng thêm luật bắt lỗi chính tả (Fuzzy Matching) dựa trên thuật toán **Levenshtein Distance**.
- Nâng cấp bộ từ điển phong phú hơn.

---
