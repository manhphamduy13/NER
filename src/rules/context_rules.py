# Context Rules (Mother/Father -> Person)

# Các từ xuất hiện TRƯỚC một thực thể để nhận diện thực thể đó
PREFIX_INDICATORS = {
    "PERSON": [
    # Đại từ & Gia đình
    "ông", "bà", "anh", "chị", "em", "chú", "bác", "cô", "dì", "cậu", "mợ", "thím", "dượng", "cháu", "con",
    "ngài", "phu nhân", "phu quân", "đồng chí",
    
    # Học thuật & Y tế (Đầy đủ & Viết tắt)
    "giáo sư", "phó giáo sư", "tiến sĩ", "thạc sĩ", "cử nhân", "kỹ sư", 
    "gs", "pgs", "ts", "ths", "ks", "cn",
    "bác sĩ", "dược sĩ", "y tá", "điều dưỡng", "lương y", "y sĩ", "bs", "ds",
    
    # Doanh nghiệp & Tổ chức
    "chủ tịch", "phó chủ tịch", "giám đốc", "tổng giám đốc", "phó giám đốc", "ceo", "cfo", "cto",
    "trưởng phòng", "phó phòng", "quản lý", "trưởng ban", "phó ban",
    "chuyên viên", "nhân viên", "trợ lý", "thư ký", "kế toán", "cố vấn", "đại diện",
    
    # Chính trị, Pháp luật & Quân sự
    "thủ tướng", "phó thủ tướng", "bộ trưởng", "thứ trưởng", "đại biểu", "bí thư",
    "đại tướng", "thượng tướng", "trung tướng", "thiếu tướng",
    "đại tá", "thượng tá", "trung tá", "thiếu tá",
    "đại úy", "thượng úy", "trung úy", "thiếu úy",
    "thẩm phán", "luật sư", "kiểm sát viên", "bị cáo", "nhân chứng",
    
    # Tôn giáo
    "linh mục", "mục sư", "giáo hoàng", "hòa thượng", "thượng tọa", "đại đức", "ni sư", "ni cô", "trụ trì",
    
    # Nghệ thuật, Thể thao & Khác
    "nghệ sĩ", "ca sĩ", "nhạc sĩ", "đạo diễn", "diễn viên", "người mẫu", "hoa hậu", "á hậu",
    "nhà văn", "nhà thơ", "nhà báo", "phóng viên", "mc", "biên tập viên",
    "cầu thủ", "huấn luyện viên", "trọng tài", "vận động viên", "thủ môn",
    "tài xế", "phi công"
],
    "LOCATION": [
    # Đơn vị Hành chính
    "tỉnh", "thành phố", "tp", "quận", "huyện", "thị xã", "phường", "xã", "thị trấn",
    "thôn", "xóm", "làng", "ấp", "bản", "khóm", "phum", "sóc", "khu phố", "tổ dân phố",
    
    # Giao thông & Địa chỉ
    "đường", "phố", "đại lộ", "quốc lộ", "tỉnh lộ", "hương lộ",
    "ngõ", "ngách", "hẻm", "kiệt", 
    "ngã ba", "ngã tư", "ngã năm", "vòng xoay", "bùng binh", "cầu vượt", "hầm chui",
    "số", "số nhà", "km",
    
    # Công trình & Khu vực công cộng
    "tòa nhà", "chung cư", "cao ốc", "khu đô thị", "kđt", "biệt thự", "cư xá",
    "bến xe", "nhà ga", "trạm", "bến phà", "sân bay", "phi trường", "bến cảng", "cảng",
    "công viên", "quảng trường", "sân vận động", "nghĩa trang",
    
    # Địa lý tự nhiên
    "sông", "hồ", "suối", "thác", "biển", "đại dương", "vịnh", "eo biển",
    "núi", "đồi", "đèo", "hang", "động", "thung lũng", "cao nguyên", "đồng bằng",
    "đảo", "quần đảo", "bán đảo",
    
    # Quốc gia & Lãnh thổ
    "nước", "quốc gia", "vương quốc", "cộng hòa", "liên bang",
    "châu", "lục địa", "miền", "vùng", "lãnh thổ", "khu vực", "địa phận",
    
    # Giới từ chỉ vị trí
    "tại", "ở"
],
    "ORGANIZATION": [
    # Doanh nghiệp & Kinh tế
    "công ty", "tổng công ty", "tập đoàn", "doanh nghiệp", "liên doanh",
    "chi nhánh", "văn phòng", "văn phòng đại diện", "nhà máy", "xí nghiệp", "phân xưởng", "cơ sở",
    "ngân hàng", "quỹ", "quỹ tín dụng", "cửa hàng", "siêu thị", "chuỗi", "đại lý", "xe khách", "trung tâm hội nghị",
    "khách sạn", "nhà hàng",
    
    # Cơ quan Nhà nước & Hành chính
    "bộ", "ban", "ngành", "cục", "tổng cục", "vụ", "cơ quan", "quốc hội", "chính phủ",
    "ủy ban", "ubnd", "hđnd", "sở", "chi cục",
    "tòa án", "viện kiểm sát", "đại sứ quán", "lãnh sự quán", "tổng lãnh sự quán",
    "đồn", "trạm", "trại giam",
    
    # Giáo dục, Y tế & Khoa học
    "trường", "đại học", "đh", "cao đẳng", "cđ", "trung cấp", "học viện", "trung tâm", "cơ sở giáo dục",
    "viện", "viện nghiên cứu", "phòng thí nghiệm",
    "bệnh viện", "bv", "trạm y tế", "phòng khám", "nha khoa", "thẩm mỹ viện", "trung tâm y tế",
    
    # Tổ chức Xã hội, Tôn giáo & Quốc tế
    "tổ chức", "hiệp hội", "liên đoàn", "hội", "câu lạc bộ", "clb", "đoàn", "đảng", "mặt trận", "nghiệp đoàn", "liên hiệp",
    "giáo hội", "tu viện", "thiền viện",
    
    # Truyền thông & Báo chí
    "báo", "tạp chí", "nhà xuất bản", "nxb", "tòa soạn", "trang tin",
    "đài", "đài phát thanh", "đài truyền hình"
],
    "EVENT": [
    "lễ", "ngày lễ", "dịp lễ", "kỉ niệm"
]
}

# Các từ hoặc cụm từ thường xuất hiện SAU thực thể
SUFFIX_INDICATORS = {
    "ORGANIZATION": [
    # Loại hình pháp lý Tiếng Việt
    "tnhh", "trách nhiệm hữu hạn", "tnhh mtv", 
    "cp", "cổ phần", 
    "dntn", "htx",
    
    # Loại hình pháp lý Quốc tế
    "jsc", "ltd", "co., ltd", "llc", "inc", "corp", "corporation", "co",
    "group", "holdings", "syndicate", "plc", "pte", "gmbh",
    
    # Khu vực, Phân hiệu & Học thuật
    "lab", "r&d", "center", 
    "vn", "apac", "asia", "global", "international", "quốc tế",
    "bank"
],
    "PERSON": [
    # Động từ phát ngôn
    "cho biết", "nói", "chia sẻ", "phát biểu", "khẳng định", "nhấn mạnh", "kể", "tâm sự", "viết", "trả lời", "bộc bạch",
    
    # Thông tin cá nhân (Tuổi, Năm sinh)
    "tuổi", "sn",
    
    # Cư trú & Nguồn gốc
    "ngụ tại", "trú tại", "thường trú", "tạm trú", "quê ở", "quê", "đến từ",
    
    # Hành động pháp lý
    "bị bắt", "khởi tố", "bị khởi tố", "lĩnh án", "ra tòa", "hầu tòa", "đầu thú",
    
    # Hành động công việc
    "ký", "xác nhận", "phê duyệt", "nhậm chức", "từ chức"
], "LOCATION": [
    # Tiếng Anh / Song ngữ (Địa chỉ, namecard, hợp đồng)
    "city", "province", "district", "ward", "state", "capital", "county",
    "street", "avenue", "road", "boulevard", "blvd", "highway",
    
    # Phương hướng & Vùng miền
    "đông", "tây", "nam", "bắc", "trung",
    "thái bình dương", "đại tây dương",
    
    # Từ nối mô tả vị trí
    "thuộc", "nằm ở", "cách", "giáp", "giáp ranh"
]
}
