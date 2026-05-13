
---

# 🏷️ Rule-Based Named Entity Recognition (NER) cho Tiếng Việt

**Hệ thống Nhận dạng Thực thể có tên (NER) tối ưu hóa bằng Cấu trúc dữ liệu và Luật (Không sử dụng AI/ML)**

Dự án Bài tập lớn môn Cấu trúc dữ liệu & Giải thuật. Hệ thống có khả năng trích xuất 7 loại thực thể (`PERSON`, `LOCATION`, `ORGANIZATION`, `DATE`, `TIME`, `PHONE`, `EMAIL`) từ văn bản tiếng Việt thuần túy bằng cách áp dụng CTDL nâng cao (Trie, Aho-Corasick) kết hợp với các luật ngữ cảnh (Context Rules), xử lý ranh giới câu và Biểu thức chính quy (Regex).

## 👥 Danh sách thành viên nhóm

| STT | Họ và Tên            | Mã Sinh Viên | Vai trò / Nhiệm vụ chính                                                                                                                                                           |
| :-: | :------------------- | :----------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | Nguyễn Thanh Duy     |   2410536    | **Data & Rules Builder:** Xây dựng tập từ điển, viết Regex nhận diện Email, Phone, Date, Time.                                                                                     |
|  2  | Hoàng Bùi Nghĩa Dũng |   2410585    | **Core DSA Engineer:** Cài đặt thuật toán Trie / Aho-Corasick để tìm kiếm chuỗi tốc độ cao.                                                                                        |
|  3  | Phạm Duy Mạnh        |   2414109    | **Core Engine & Tokenizer:** Tách token, nhận diện chữ hoa, cửa sổ ngữ cảnh và phối hợp toàn bộ pipeline (Regex → Dictionary → Context Rules → Conflict Resolution/Longest Match). |
|  4  | Đoàn Hiếu Minh       |   2412036    | **Pipeline, IO & Eval:** Ghép nối hệ thống (main.py), xử lý đọc/ghi file (JSON/TXT), viết test case, đo F1 và CLI.                                                                 |

## 🚀 Các tính năng nổi bật (Dựa trên Engine Pipeline)

1. **Quét từ điển siêu tốc (Dictionary-based & Aho-Corasick):** Trích xuất `PERSON`, `LOCATION`, `ORGANIZATION` và `DATE` (Ngày lễ đặc biệt từ `date.txt`) với độ trễ tính bằng mili-giây.
2. **Nhận diện mẫu chuẩn (Regex-based):** Xử lý chính xác định dạng linh hoạt của `PHONE`, `EMAIL`, và định dạng thời gian dạng số (`DATE`, `TIME`).
3. **Thuật toán sinh Tên người động (Dynamic Person Detection):**
   - Tự động ghép nối [Họ] + [Tên đệm] + [Tên chính] từ bộ dữ liệu hạt giống (seed names).
   - Tự động bóc tách danh sách người được liệt kê qua dấu phẩy (`,`) hoặc từ nối (`và`, `hoặc`).
4. **Luật Ngữ cảnh & Ranh giới câu (Context Rules & Boundary Checks):**
   - Nhận diện thực thể chưa biết bằng các từ chỉ báo Tiền tố/Hậu tố (VD: _"Giám đốc", "Công ty", "tại"_).
   - **Đặc biệt:** Thuật toán tự động ngắt cửa sổ tìm kiếm khi gặp dấu chấm câu (`.`, `!`, `?`, `\n`) để chặn lỗi nhận diện chéo sai ngữ cảnh.
5. **Giải quyết xung đột (Conflict Resolution):** Xử lý mượt mà hiện tượng thực thể chồng lấp (Overlapping) bằng nguyên tắc **Greedy Longest Match** kết hợp độ ưu tiên nguồn: `Dict > Regex > Context`.

## 🧠 Các Cấu trúc dữ liệu & Giải thuật được áp dụng

Để thỏa mãn yêu cầu **không sử dụng Machine Learning/Thư viện AI**, hệ thống là sự kết hợp của:

- **Trie (Cây tiền tố):** Lưu trữ hàng trăm ngàn từ khóa, giảm độ phức tạp tìm kiếm từ $O(N \times M)$ xuống $O(M)$.
- **Aho-Corasick Automaton:** Xây dựng cỗ máy trạng thái (FSM) hỗ trợ Failure Links, giúp duyệt toàn bộ văn bản đầu vào **chỉ 1 lần duy nhất** nhưng phát hiện mọi biến thể thực thể.
- **Hash Set (`frozenset`):** Tra cứu với độ phức tạp $O(1)$ cho các tập hợp Stop-words, Prefix/Suffix Indicators, và Built-in Name Seeds.

## 📂 Cấu trúc thư mục (Project Structure)

```text
NER_Project/
├── data/
│   ├── dictionaries/       # Chứa các file từ điển (*.txt bao gồm date.txt)
│   ├── input/              # File văn bản thô đầu vào (sample.txt)
│   └── output/             # Thư mục chứa kết quả xuất ra (result.json)
├── src/
│   ├── data_structures/    # Cài đặt CTDL (Trie, Aho-Corasick Automaton)
│   ├── rules/              # Các cấu hình Regex, Prefix/Suffix indicators
│   ├── core/               # Engine chính (ner_engine.py, tokenizer.py)
│   └── utils/              # Tiện ích đọc/ghi file (file_io.py) và đánh giá (evaluation.py)
├── tests/                  # Bộ Test case tự động (kiểm tra IO, Metrics, Dictionaries)
├── main.py                 # File thực thi chương trình
├── README.md               # Tài liệu dự án (File này)
└── requirements.txt        # Các thư viện môi trường cần thiết (VD: pytest)
```

## ⚙️ Hướng dẫn cài đặt

**Yêu cầu hệ thống:** Python 3.8+. Mã nguồn thuần túy, không phụ thuộc thư viện AI/ML nặng.

**Bước 1:** Clone repository về máy

```bash
git clone https://github.com/manhphamduy13/NER.git
cd NER
```

**Bước 2:** Đảm bảo thư mục `data/dictionaries/` có chứa các file từ điển (có thể lưu với chuẩn `UTF-8-SIG` để tránh lỗi BOM):

- `persons.txt`, `locations.txt`, `organizations.txt`, `date.txt`
- `persons_surname.txt`, `persons_name_parts.txt`

**Bước 3:** Chạy chương trình chính hoặc chạy bộ Tests

```bash
python main.py
# Hoặc chạy kiểm thử tự động
pytest tests/
```

## 💻 Hướng dẫn sử dụng (Usage API)

Hệ thống được đóng gói thông qua class `NEREngine`, bạn có thể dễ dàng gọi ở bất kỳ file nào:

```python
from src.core.ner_engine import NEREngine
import json

# 1. Khởi tạo Engine (Tự động nạp bộ Trie, Rules và Dictionaries)
engine = NEREngine(dict_dir="data/dictionaries")

# 2. Text đầu vào
text = "Sáng ngày 12-05-2024, ông Phạm Nhật Vượng gửi email test_ner@gmail.com và tổ chức họp tại Hà Nội nhân dịp Quốc tế Phụ nữ."

# 3. Trích xuất
results = engine.extract(text)

# 4. In kết quả chuẩn định dạng JSON
print(json.dumps([e.to_dict() for e in results], ensure_ascii=False, indent=2))
```

**Mẫu Output (`Entity.to_dict()`):**

```json[
  {
    "word": "ngày 12-05-2024",
    "label": "DATE",
    "start": 5,
    "end": 20,
    "source": "regex",
    "score": 1.0
  },
  {
    "word": "Phạm Nhật Vượng",
    "label": "PERSON",
    "start": 26,
    "end": 41,
    "source": "dynamic",
    "score": 0.9
  },
  {
    "word": "test_ner@gmail.com",
    "label": "EMAIL",
    "start": 52,
    "end": 70,
    "source": "regex",
    "score": 1.0
  },
  {
    "word": "Hà Nội",
    "label": "LOCATION",
    "start": 91,
    "end": 97,
    "source": "dict",
    "score": 1.0
  },
  {
    "word": "Quốc tế Phụ nữ",
    "label": "DATE",
    "start": 107,
    "end": 121,
    "source": "dict",
    "score": 1.0
  }
]
```

_(Lưu ý field `source` ghi chú rõ thực thể được tìm ra nhờ cơ chế nào: regex, dict, dynamic hay context)._

## 📈 Đánh giá & Cải thiện trong tương lai (Future Works)

- Tự động hóa Pipeline tính toán các chỉ số `Precision`, `Recall`, `F1-score` thông qua module `evaluation.py`.
- Xây dựng luật bắt lỗi chính tả tiếng Việt (Fuzzy Matching) dựa trên thuật toán **Khoảng cách Levenshtein (Levenshtein Distance)** để tăng sức chịu lỗi của văn bản.
- Tối ưu hóa quá trình tiền xử lý dấu câu và mở rộng kho từ điển (Dictionaries) để tăng độ bao phủ (Coverage).
