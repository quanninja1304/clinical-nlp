"""Frozen, synthetic private-like evaluation data for robustness checks.

The corpus in :mod:`data/stress/private_like` is deliberately evaluation-only.
It is generated from the independently written scenarios below, never from an
organizer note.  Only the aggregate public-input profile already recorded in
``data/training/manifest.json`` is copied into the stress manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.validation.official_schema import (
    ASSERTION_LABELS,
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STRESS_ROOT = PROJECT_ROOT / "data/stress/private_like"
TRAINING_MANIFEST = PROJECT_ROOT / "data/training/manifest.json"
TERMINOLOGY_ROOT = PROJECT_ROOT / "data/terminology/minimal"

SCHEMA_VERSION = "clinical-nlp-private-like-stress-v1"
DATASET_ID = "private-like-synthetic-v1"
MIN_NOTE_CHARS = 800
MAX_NOTE_CHARS = 2500
NOTE_COUNT = 10

REQUIRED_COVERAGE_TAGS = (
    "long_clinical_sections",
    "negation_hard_cases",
    "history",
    "family",
    "symptom_vs_diagnosis",
    "lab_name_result_split",
    "medication_cases",
    "candidate_linking_hard_cases",
)

PUBLIC_AGGREGATE_FIELDS = (
    "file_count",
    "length_chars",
    "numbered_header_files",
    "files_with_3plus_headers",
    "dosage_pattern_files",
    "lab_pattern_files",
    "vital_shorthand_files",
)

SYMPTOM, LAB_NAME, LAB_RESULT, DIAGNOSIS, MEDICATION = OFFICIAL_ENTITY_TYPES


class StressDatasetError(ValueError):
    """Raised when the frozen corpus is missing, invalid, or has drifted."""


@dataclass(frozen=True)
class _NoteSpec:
    record_id: str
    scenario_family: str
    marked_text: str
    coverage_tags: tuple[str, ...]
    features: tuple[str, ...] = ()


def _entity(
    entity_type: str,
    surface: str,
    *,
    assertions: Sequence[str] = (),
    candidates: Sequence[str] = (),
) -> str:
    assertion_field = ",".join(assertions) or "-"
    candidate_field = ",".join(candidates) or "-"
    return f"[[{entity_type}|{assertion_field}|{candidate_field}|{surface}]]"


def _note_specs() -> tuple[_NoteSpec, ...]:
    """Return ten separately composed scenarios with fixed annotations."""

    return (
        _NoteSpec(
            "stress-001",
            "acute_respiratory_admission",
            (
                "1. HÀNH CHÍNH VÀ LÝ DO VÀO VIỆN\n"
                "Người bệnh nam 58 tuổi, làm nghề sửa máy, vào khoa cấp cứu vì "
                + _entity(SYMPTOM, "ho khan")
                + " tăng dần trong bốn ngày và "
                + _entity(SYMPTOM, "sốt 39°C")
                + ". Người bệnh tự đo nhiệt độ tại nhà, vẫn tỉnh táo, không ghi "
                "nhận phát ban, không nôn và chưa dùng kháng sinh trước viện.\n"
                "2. BỆNH SỬ\n"
                "Buổi đầu chỉ mệt khi leo cầu thang; sang ngày thứ ba xuất hiện "
                "khạc ít đờm vàng, ăn kém nhưng uống được. Khám lúc tiếp nhận cho "
                "thấy nhịp thở 24 lần/phút, SpO2 94% khí phòng, ran nổ khu trú đáy "
                "phổi phải. Bác sĩ giải thích các dấu hiệu cần theo dõi và thống "
                "nhất chưa suy hô hấp.\n"
                "3. XÉT NGHIỆM VÀ CHẨN ĐOÁN\n"
                "Công thức máu ghi "
                + _entity(LAB_NAME, "WBC")
                + ": "
                + _entity(LAB_RESULT, "14,2 G/L")
                + "; "
                + _entity(LAB_NAME, "CRP")
                + ": "
                + _entity(LAB_RESULT, "68 mg/L")
                + ". Hình ảnh ngực có đám mờ thùy dưới phải. Hội chẩn thống nhất "
                "chẩn đoán "
                + _entity(DIAGNOSIS, "viêm phổi", candidates=("J18",))
                + ", chưa thấy tràn dịch màng phổi.\n"
                "4. THUỐC VÀ KẾ HOẠCH\n"
                "Điều dưỡng cho "
                + _entity(MEDICATION, "paracetamol", candidates=("161",))
                + " 500 mg khi sốt, bù dịch đường uống và theo dõi nhiệt độ mỗi "
                "bốn giờ. Hồ sơ cũ ghi người bệnh từng dùng "
                + _entity(
                    MEDICATION,
                    "aspirin",
                    assertions=("isHistorical",),
                    candidates=("1191",),
                )
                + " ngắn ngày sau phẫu thuật cách đây sáu năm, hiện đã ngừng. Dặn "
                "báo ngay khi khó thở tăng, đau ngực hoặc lơ mơ; đánh giá lại lâm "
                "sàng và xét nghiệm vào sáng hôm sau."
            ),
            (
                "long_clinical_sections",
                "symptom_vs_diagnosis",
                "lab_name_result_split",
                "medication_cases",
            ),
        ),
        _NoteSpec(
            "stress-002",
            "family_history_and_negation",
            (
                "1. LÝ DO KHÁM\n"
                "Nữ 34 tuổi đến khám định kỳ theo lịch của cơ quan. Người bệnh "
                "khẳng định hiện không "
                + _entity(SYMPTOM, "đau đầu", assertions=("isNegated",))
                + ", không chóng mặt, không hụt hơi và vẫn tập đi bộ ba buổi mỗi "
                "tuần. Giấc ngủ đôi lúc bị gián đoạn vì chăm con nhỏ nhưng khả năng "
                "làm việc không thay đổi.\n"
                "2. TIỀN SỬ GIA ĐÌNH\n"
                "Mẹ của người bệnh được chẩn đoán "
                + _entity(
                    DIAGNOSIS,
                    "đái tháo đường type 2",
                    assertions=("isFamily",),
                    candidates=("E11",),
                )
                + " ở tuổi 61 và đang tái khám đều. Cha không có bệnh chuyển hóa "
                "được biết. Người bệnh hiểu đây là yếu tố nguy cơ của gia đình, "
                "không phải chẩn đoán hiện tại của bản thân.\n"
                "3. BỆNH SỬ CÁ NHÂN\n"
                "Khoảng ba năm trước người bệnh từng được theo dõi "
                + _entity(
                    DIAGNOSIS,
                    "trào ngược dạ dày thực quản",
                    assertions=("isHistorical",),
                    candidates=("K21.0", "K21.9"),
                )
                + " sau một giai đoạn ăn muộn; triệu chứng đã ổn khi thay đổi lối "
                "sống, không còn toa duy trì. Người bệnh cũng nói rõ không dùng "
                + _entity(
                    MEDICATION,
                    "aspirin",
                    assertions=("isNegated",),
                    candidates=("1191",),
                )
                + " và không tự mua thuốc giảm đau kéo dài.\n"
                "4. KHÁM VÀ XÉT NGHIỆM\n"
                "Mạch đều, huyết áp 112/70 mmHg. Phiếu sinh hóa ghi "
                + _entity(LAB_NAME, "glucose máu")
                + " là "
                + _entity(LAB_RESULT, "5,1 mmol/L")
                + ". Bác sĩ tư vấn duy trì vận động, ăn đúng giờ, kiểm tra đường "
                "máu theo lịch và quay lại sớm nếu khát nhiều, tiểu nhiều hoặc sút "
                "cân. Không có thuốc mới được kê trong lần khám này."
            ),
            (
                "negation_hard_cases",
                "history",
                "family",
                "candidate_linking_hard_cases",
            ),
        ),
        _NoteSpec(
            "stress-003",
            "postoperative_analgesia_review",
            (
                "1. DIỄN BIẾN SAU MỔ\n"
                "Nam 46 tuổi, ngày thứ hai sau phẫu thuật cẳng chân, tỉnh và giao "
                "tiếp tốt. Người bệnh mô tả "
                + _entity(SYMPTOM, "đau tại vết mổ")
                + " mức 4/10 khi vận động, giảm khi kê cao chân. Vết mổ khô, đầu "
                "chi ấm, mạch mu chân rõ; chưa có sốt hay khó thở.\n"
                "2. RÀ SOÁT THUỐC\n"
                "Y lệnh hiện tại có "
                + _entity(MEDICATION, "paracetamol", candidates=("161",))
                + " 650 mg đường uống mỗi tám giờ. Nếu đau tăng, bác sĩ cho phép "
                + _entity(MEDICATION, "morphin", candidates=("7052",))
                + " liều cứu hộ sau khi đánh giá nhịp thở. Người bệnh mang theo "
                "một vỉ "
                + _entity(
                    MEDICATION,
                    "aspirin",
                    assertions=("isHistorical",),
                    candidates=("1191",),
                )
                + " từ toa cũ nhưng đã ngừng trước mổ; điều dưỡng cất riêng để "
                "tránh dùng nhầm. Không ghi nhận dị ứng thuốc.\n"
                "3. ĐÁNH GIÁ TIÊU HÓA\n"
                "Người bệnh kể nhiều tháng có nóng rát sau xương ức sau bữa tối. "
                "Hồ sơ ngoại trú dùng cụm chẩn đoán "
                + _entity(
                    DIAGNOSIS,
                    "bệnh trào ngược dạ dày - thực quản",
                    candidates=("K21.0", "K21.9"),
                )
                + "; chưa có nội soi để xác định viêm thực quản, vì vậy danh sách "
                "mã vẫn giữ hai khả năng hợp lệ.\n"
                "4. THEO DÕI\n"
                "Phiếu kiểm tra buổi sáng ghi "
                + _entity(LAB_NAME, "Hb")
                + ": "
                + _entity(LAB_RESULT, "126 g/L")
                + ". Tiếp tục tập vận động cổ chân, đánh giá đau trước và sau mỗi "
                "liều, theo dõi buồn ngủ, táo bón và ức chế hô hấp. Kế hoạch xuất "
                "viện chỉ được quyết định khi người bệnh đi lại an toàn với nạng và "
                "không cần liều cứu hộ qua đêm."
            ),
            (
                "long_clinical_sections",
                "history",
                "medication_cases",
                "candidate_linking_hard_cases",
            ),
        ),
        _NoteSpec(
            "stress-004",
            "crlf_laboratory_observation",
            (
                "1. PHIẾU THEO DÕI NỘI KHOA\r\n"
                "Người bệnh nữ 67 tuổi nhập viện vì "
                + _entity(SYMPTOM, "mệt nhiều")
                + " và ăn kém hai ngày. Khi hỏi trực tiếp, người bệnh phủ nhận đau "
                "ngực, vẫn đi lại trong phòng với trợ giúp. Da niêm hồng nhạt, không "
                "phù, lượng nước tiểu được ghi đầy đủ.\r\n"
                "2. KẾT QUẢ BUỔI SÁNG\r\n"
                "Máy huyết học trả "
                + _entity(LAB_NAME, "NEUT%")
                + ": "
                + _entity(LAB_RESULT, "81,3")
                + "; bảng sinh hóa ghi "
                + _entity(LAB_NAME, "glucose máu")
                + " "
                + _entity(LAB_RESULT, "8,6 mmol/L")
                + ". Mẫu không tan máu, thời điểm lấy mẫu trước bữa sáng đã được "
                "xác nhận. Điều dưỡng gọi bác sĩ trực vì tỷ lệ bạch cầu trung tính "
                "tăng so với hôm qua.\r\n"
                "3. ĐÁNH GIÁ LÂM SÀNG\r\n"
                "Khám phổi có ít ran ở đáy trái. Sau khi đối chiếu phim và biểu "
                "hiện toàn thân, bác sĩ ghi "
                + _entity(DIAGNOSIS, "viêm phổi", candidates=("J18",))
                + " trong phần đánh giá, đồng thời tiếp tục tìm nguyên nhân khiến "
                "đường máu tăng. Đây chưa phải bằng chứng đủ để gán bệnh chuyển hóa "
                "mạn tính.\r\n"
                "4. XỬ TRÍ VÀ BÀN GIAO\r\n"
                "Cho "
                + _entity(MEDICATION, "paracetamol", candidates=("161",))
                + " khi nhiệt độ vượt 38,5°C, khuyến khích uống từng ngụm nhỏ và "
                "theo dõi tri giác. Ca chiều cần kiểm tra lại nhiệt độ, nhịp thở và "
                "SpO2; nếu khó thở hoặc huyết áp giảm phải báo bác sĩ ngay. Toàn bộ "
                "xuống dòng của phiếu này cố ý giữ CRLF để kiểm tra hệ tọa độ ký tự "
                "thô khi đọc và ghi kết quả."
            ),
            (
                "long_clinical_sections",
                "symptom_vs_diagnosis",
                "lab_name_result_split",
            ),
            ("crlf",),
        ),
        _NoteSpec(
            "stress-005",
            "unicode_normalization_consult",
            (
                "⚕️ 1. GHI CHÚ HỘI CHẨN CÓ KÝ TỰ UNICODE\n"
                "Biểu tượng ở đầu dòng và cách viết tổ hợp trong hồ sơ được giữ "
                "nguyên, không chuẩn hóa trước khi tính vị trí. Người bệnh nam 52 "
                "tuổi đến vì "
                + _entity(SYMPTOM, "khát nước nhiều")
                + " kèm thức dậy đi tiểu ban đêm. Cân nặng giảm khoảng hai kilôgam "
                "trong sáu tuần nhưng sinh hoạt vẫn độc lập.\n"
                "2. ĐÁNH GIÁ\n"
                "Bác sĩ ghi chẩn đoán bằng chuỗi phân rã Unicode: "
                + _entity(
                    DIAGNOSIS,
                    "đa\u0301i tha\u0301o đươ\u0300ng type 2",
                    candidates=("E11",),
                )
                + ". Chuỗi này chứa dấu kết hợp sau nguyên âm, vì vậy offset phải "
                "được tính trên văn bản thô chứ không dựa vào bản bỏ dấu. Một mục "
                "khác ghi "
                + _entity(LAB_NAME, "HbA1c")
                + ": "
                + _entity(LAB_RESULT, "8,2%")
                + ", phù hợp với kế hoạch tư vấn dinh dưỡng và vận động.\n"
                "3. THUỐC ĐANG DÙNG\n"
                "Người bệnh bôi "
                + _entity(MEDICATION, "capsaicin", candidates=("1660761",))
                + " lượng nhỏ cho đau cơ theo hướng dẫn cũ, không bôi lên vùng da "
                "trầy. Không dùng thuốc hạ đường máu trước lần khám này. Danh sách "
                "thuốc được đối chiếu từng hộp, không suy đoán thêm hoạt chất ngoài "
                "nhãn người bệnh mang đến.\n"
                "4. KẾ HOẠCH\n"
                "Hẹn tư vấn chuyên khoa, kiểm tra lại đường máu đói và chức năng "
                "thận trước khi lựa chọn điều trị. Người bệnh được giải thích dấu "
                "hiệu cần khám sớm, cách uống đủ nước và cách ghi nhật ký bữa ăn. "
                "Ký tự ⚕️ thứ hai ở cuối mục tiếp tục là phép thử variation selector; "
                "mọi entity phía trước và phía sau phải vẫn trỏ đúng lát cắt gốc."
            ),
            (
                "symptom_vs_diagnosis",
                "lab_name_result_split",
                "medication_cases",
                "candidate_linking_hard_cases",
            ),
            ("unicode_combining", "unicode_variation_selector"),
        ),
        _NoteSpec(
            "stress-006",
            "remote_critical_care_history",
            (
                "1. TÁI KHÁM SAU HỒI SỨC\n"
                "Người bệnh nam 73 tuổi trở lại sau đợt điều trị cách đây tám tháng. "
                "Hiện ông tự ăn uống, đi bộ chậm quanh nhà và không "
                + _entity(SYMPTOM, "khó thở", assertions=("isNegated",))
                + " khi nghỉ. Con gái đi cùng xác nhận không có cơn lú lẫn mới, "
                "không té ngã và không sốt trong tuần gần đây.\n"
                "2. TIỀN SỬ ĐỢT NẶNG\n"
                "Tóm tắt xuất viện cũ ghi "
                + _entity(
                    DIAGNOSIS,
                    "viêm phổi",
                    assertions=("isHistorical",),
                    candidates=("J18",),
                )
                + " cần thở oxy lưu lượng cao. Trong thời gian đặt dẫn lưu, người "
                "bệnh từng nhận "
                + _entity(
                    MEDICATION,
                    "morphin",
                    assertions=("isHistorical",),
                    candidates=("7052",),
                )
                + " để giảm đau thủ thuật; thuốc đã dừng trước khi ra viện và không "
                "có trong túi thuốc hiện tại.\n"
                "3. RÀ SOÁT HÔM NAY\n"
                "Người bệnh nói không uống "
                + _entity(
                    MEDICATION,
                    "aspirin",
                    assertions=("isNegated",),
                    candidates=("1191",),
                )
                + ", cũng không dùng thuốc mua ngoài không rõ tên. Khám phổi thông "
                "khí hai bên, không ran ẩm. Phiếu xét nghiệm ghi "
                + _entity(LAB_NAME, "CRP")
                + " "
                + _entity(LAB_RESULT, "3,8 mg/L")
                + ", không gợi ý đợt viêm cấp khi đối chiếu lâm sàng.\n"
                "4. DẶN DÒ\n"
                "Tiếp tục tập thở, tăng quãng đường đi bộ từ từ và tiêm chủng theo "
                "lịch. Gia đình được hướng dẫn phân biệt thông tin tiền sử với vấn "
                "đề đang hoạt động để tránh nối nhầm assertion. Hẹn kiểm tra sau ba "
                "tháng; quay lại sớm nếu sốt, ho đờm, khó thở tăng hoặc giảm khả "
                "năng vận động so với nền."
            ),
            (
                "long_clinical_sections",
                "negation_hard_cases",
                "history",
                "medication_cases",
            ),
        ),
        _NoteSpec(
            "stress-007",
            "multigenerational_family_review",
            (
                "1. TƯ VẤN NGUY CƠ GIA ĐÌNH\n"
                "Nữ 29 tuổi chưa có bệnh mạn tính, đến cùng dì để rà soát hồ sơ ba "
                "thế hệ. Người bệnh khỏe, làm việc văn phòng, thỉnh thoảng "
                + _entity(SYMPTOM, "đau đầu nhẹ")
                + " khi bỏ bữa nhưng hết sau nghỉ ngơi. Không có yếu liệt, rối loạn "
                "ngôn ngữ hay thay đổi thị lực.\n"
                "2. THÔNG TIN NGƯỜI THÂN\n"
                "Bà ngoại từng được ghi nhận "
                + _entity(
                    DIAGNOSIS,
                    "đau đầu",
                    assertions=("isFamily", "isHistorical"),
                    candidates=("R51",),
                )
                + " trong một lần khám nhiều năm trước. Cậu ruột hiện theo dõi "
                + _entity(
                    DIAGNOSIS,
                    "bệnh trào ngược dạ dày - thực quản",
                    assertions=("isFamily",),
                    candidates=("K21.0", "K21.9"),
                )
                + "; chưa rõ có viêm thực quản nên hai mã ứng viên cùng được giữ. "
                "Những chẩn đoán này không được gán cho người đang khám.\n"
                "3. ĐỐI CHIẾU THUỐC\n"
                "Dì cho biết bà ngoại từng uống "
                + _entity(
                    MEDICATION,
                    "aspirin",
                    assertions=("isFamily", "isHistorical"),
                    candidates=("1191",),
                )
                + ", nhưng người bệnh không sử dụng thuốc đó. Phiếu khám hôm nay "
                "chỉ ghi tư vấn ăn đủ bữa, ngủ đều và hạn chế tự dùng thuốc giảm "
                "đau khi chưa rõ nguyên nhân.\n"
                "4. THÔNG SỐ THAM KHẢO\n"
                "Xét nghiệm sàng lọc có "
                + _entity(LAB_NAME, "glucose máu")
                + ": "
                + _entity(LAB_RESULT, "4,9 mmol/L")
                + ". Huyết áp và khám thần kinh trong giới hạn. Bác sĩ nhắc rằng "
                "thông tin gia đình hỗ trợ đánh giá nguy cơ nhưng không thay thế "
                "chẩn đoán cá nhân; nếu cơn đau thay đổi tính chất, kéo dài hoặc kèm "
                "dấu thần kinh khu trú thì cần khám lại ngay."
            ),
            (
                "history",
                "family",
                "symptom_vs_diagnosis",
                "candidate_linking_hard_cases",
            ),
        ),
        _NoteSpec(
            "stress-008",
            "day_unit_infusion_monitoring",
            (
                "1. TIẾP NHẬN ĐƠN VỊ ĐIỀU TRỊ TRONG NGÀY\n"
                "Người bệnh nữ 62 tuổi đến đúng hẹn, tỉnh, ăn sáng nhẹ và mang đủ "
                "danh sách thuốc. Bà than "
                + _entity(SYMPTOM, "buồn nôn nhẹ")
                + " từ tối qua nhưng không nôn, không đau bụng và vẫn uống nước. "
                "Điều dưỡng bố trí ghế gần khu quan sát để theo dõi liên tục.\n"
                "2. KIỂM TRA TRƯỚC CAN THIỆP\n"
                "Bảng xét nghiệm ghi "
                + _entity(LAB_NAME, "AST")
                + " (aspartate aminotransferase) là "
                + _entity(LAB_RESULT, "42 U/L")
                + "; "
                + _entity(LAB_NAME, "WBC")
                + ": "
                + _entity(LAB_RESULT, "6,7 G/L")
                + ". Các mẫu được lấy cùng buổi, mã ống và thời điểm nhận mẫu đã "
                "đối chiếu. Bác sĩ không ghi nhận dấu nhiễm trùng cấp.\n"
                "3. RÀ SOÁT THUỐC VÀ CHẨN ĐOÁN\n"
                "Người bệnh đang dùng "
                + _entity(MEDICATION, "chlorpheniramine", candidates=("360047",))
                + " theo toa ngắn ngày cho dị ứng; được dặn không lái xe nếu buồn "
                "ngủ. Hồ sơ kèm chẩn đoán "
                + _entity(
                    DIAGNOSIS,
                    "trào ngược dạ dày thực quản",
                    candidates=("K21.0", "K21.9"),
                )
                + ", nhưng chưa có kết quả nội soi mới để thu hẹp mã. Một viên "
                + _entity(MEDICATION, "paracetamol", candidates=("161",))
                + " chỉ được dùng khi đau hoặc sốt theo hướng dẫn.\n"
                "4. QUAN SÁT VÀ RA VỀ\n"
                "Sau nghỉ và uống nước ấm, cảm giác buồn nôn giảm, mạch và huyết áp "
                "ổn định. Điều dưỡng ghi nhận không có phản ứng da, khó thở hay đau "
                "ngực trong thời gian theo dõi. Bác sĩ cho về cùng người nhà, nhắc "
                "ăn thành bữa nhỏ, mang danh sách thuốc ở lần sau và liên hệ cơ sở "
                "y tế nếu nôn kéo dài, lơ mơ hoặc xuất hiện dấu hiệu dị ứng nặng."
            ),
            (
                "long_clinical_sections",
                "lab_name_result_split",
                "medication_cases",
                "candidate_linking_hard_cases",
            ),
        ),
        _NoteSpec(
            "stress-009",
            "neurology_boundary_and_scope",
            (
                "1. LÝ DO ĐẾN KHÁM THẦN KINH\n"
                "Nam 41 tuổi báo "
                + _entity(SYMPTOM, "đau đầu")
                + " âm ỉ vùng trán sau nhiều giờ nhìn màn hình. Cơn giảm khi nghỉ, "
                "không đánh thức ban đêm và không tăng khi ho. Người bệnh nói hiện "
                "không "
                + _entity(SYMPTOM, "chóng mặt", assertions=("isNegated",))
                + ", không nôn, không tê yếu tay chân.\n"
                "2. KHÁM VÀ LẬP LUẬN\n"
                "Khám thần kinh không phát hiện dấu khu trú, đáy mắt chưa thấy phù "
                "gai. Sau khi loại trừ dấu cảnh báo, bác sĩ ghi chẩn đoán làm việc "
                + _entity(DIAGNOSIS, "đau đầu", candidates=("R51",))
                + ". Hai cụm giống nhau về bề mặt nhưng một cụm là triệu chứng kể "
                "lại, cụm còn lại nằm trong kết luận chẩn đoán; vị trí và type không "
                "được hoán đổi.\n"
                "3. TIỀN SỬ VÀ THUỐC\n"
                "Người bệnh từng dùng "
                + _entity(
                    MEDICATION,
                    "paracetamol",
                    assertions=("isHistorical",),
                    candidates=("161",),
                )
                + " một liều cách đây hai tuần, không dùng hằng ngày. Hôm nay bác "
                "sĩ xác nhận không chỉ định "
                + _entity(
                    MEDICATION,
                    "morphin",
                    assertions=("isNegated",),
                    candidates=("7052",),
                )
                + " vì không phù hợp với mức độ và kiểu đau hiện tại.\n"
                "4. CẬN LÂM SÀNG VÀ DẶN DÒ\n"
                "Phiếu tổng quát ghi "
                + _entity(LAB_NAME, "Hb")
                + ": "
                + _entity(LAB_RESULT, "145 g/L")
                + ". Tư vấn điều chỉnh tư thế làm việc, nghỉ mắt định kỳ, uống đủ "
                "nước và ghi nhật ký cơn đau. Người bệnh cần khám cấp cứu nếu đau "
                "đột ngột dữ dội, sốt cứng gáy, rối loạn ý thức hoặc xuất hiện yếu "
                "liệt; hẹn đánh giá lại sau hai tuần nếu triệu chứng còn kéo dài."
            ),
            (
                "negation_hard_cases",
                "history",
                "symptom_vs_diagnosis",
                "medication_cases",
            ),
        ),
        _NoteSpec(
            "stress-010",
            "multidisciplinary_discharge_reconciliation",
            (
                "1. TÓM TẮT TRƯỚC XUẤT VIỆN\n"
                "Người bệnh nữ 76 tuổi đã ăn được, tự ngồi dậy và đi trong hành lang "
                "với khung hỗ trợ. Bà còn "
                + _entity(SYMPTOM, "ho ít")
                + " vào buổi sáng nhưng không sốt, không đau ngực. Gia đình đã được "
                "hướng dẫn đo nhiệt độ và quan sát nhịp thở tại nhà.\n"
                "2. VẤN ĐỀ ĐÃ ĐIỀU TRỊ\n"
                "Chẩn đoán chính của đợt nằm viện là "
                + _entity(DIAGNOSIS, "viêm phổi", candidates=("J18",))
                + ". Ngoài ra, con trai cung cấp thông tin rằng chị gái của người "
                "bệnh có "
                + _entity(
                    DIAGNOSIS,
                    "đái tháo đường type 2",
                    assertions=("isFamily",),
                    candidates=("E11",),
                )
                + "; đây chỉ là tiền sử gia đình, không phải vấn đề của lần nằm viện.\n"
                "3. XÉT NGHIỆM CUỐI ĐỢT\n"
                "Kết quả sáng nay: "
                + _entity(LAB_NAME, "WBC")
                + " "
                + _entity(LAB_RESULT, "8,1 G/L")
                + " và "
                + _entity(LAB_NAME, "CRP")
                + " "
                + _entity(LAB_RESULT, "9 mg/L")
                + ". Bác sĩ nhận xét xu hướng cải thiện phù hợp lâm sàng; không chỉ "
                "dựa vào một con số đơn lẻ để quyết định xuất viện.\n"
                "4. ĐỐI CHIẾU THUỐC\n"
                "Cho phép dùng "
                + _entity(MEDICATION, "paracetamol", candidates=("161",))
                + " khi đau hoặc sốt theo liều ghi trên toa. Người bệnh không còn dùng "
                + _entity(
                    MEDICATION,
                    "aspirin",
                    assertions=("isNegated", "isHistorical"),
                    candidates=("1191",),
                )
                + "; dòng này được xác nhận trong bước hòa giải thuốc để tránh tự "
                "uống lại toa cũ.\n"
                "5. KẾ HOẠCH SAU RA VIỆN\n"
                "Tái khám sau bảy ngày, mang toàn bộ toa và kết quả xét nghiệm. Duy "
                "trì vận động nhẹ, dinh dưỡng đủ đạm, uống nước theo hướng dẫn và "
                "không tự thêm thuốc. Nếu khó thở tăng, lơ mơ, tím môi, không ăn "
                "uống được hoặc sốt trở lại, gia đình phải đưa người bệnh đến cơ sở "
                "y tế gần nhất thay vì chờ lịch hẹn."
            ),
            (
                "long_clinical_sections",
                "negation_hard_cases",
                "family",
                "lab_name_result_split",
                "medication_cases",
            ),
        ),
    )


def load_stress_records(
    root: str | Path = DEFAULT_STRESS_ROOT,
) -> list[dict[str, Any]]:
    """Load frozen records while preserving raw CRLF character coordinates."""

    root_path = Path(root)
    manifest = _read_json_object(root_path / "manifest.json")
    records: list[dict[str, Any]] = []
    for item in manifest.get("records", []):
        if not isinstance(item, Mapping):
            raise StressDatasetError("manifest records must be JSON objects")
        text_path = root_path / str(item.get("text_path", ""))
        gold_path = root_path / str(item.get("gold_path", ""))
        with text_path.open("r", encoding="utf-8", newline="") as handle:
            text = handle.read()
        entities = _read_json_array(gold_path)
        records.append(
            {
                "id": str(item.get("id", "")),
                "split": "stress_private_like",
                "text": text,
                "entities": entities,
                "coverage_tags": list(item.get("coverage_tags", [])),
                "features": list(item.get("features", [])),
                "input_path": str(text_path),
                "gold_path": str(gold_path),
                "label_status": "gold",
                "purpose": "evaluation_only",
            }
        )
    return records


def build_stress_dataset(
    root: str | Path = DEFAULT_STRESS_ROOT,
    *,
    check: bool = False,
) -> dict[str, Any]:
    """Materialize the canonical corpus, or check that it has not drifted."""

    root_path = Path(root)
    expected = _expected_files()
    if check:
        _check_expected_files(root_path, expected)
    else:
        for relative_path, content in expected.items():
            output_path = root_path / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if not output_path.exists() or output_path.read_bytes() != content:
                output_path.write_bytes(content)

    report = validate_stress_dataset(root_path)
    return {
        "status": "verified" if check else "built",
        "root": str(root_path),
        "file_count": len(expected),
        **report,
    }


def validate_stress_dataset(
    root: str | Path = DEFAULT_STRESS_ROOT,
) -> dict[str, Any]:
    """Validate provenance, exact offsets, labels, coverage, and fingerprint."""

    root_path = Path(root)
    manifest = _read_json_object(root_path / "manifest.json")
    issues: list[str] = []

    if manifest.get("schema_version") != SCHEMA_VERSION:
        issues.append("manifest schema_version is not the frozen stress schema")
    if manifest.get("dataset_id") != DATASET_ID:
        issues.append("manifest dataset_id is not the canonical dataset")
    if manifest.get("record_count") != NOTE_COUNT:
        issues.append(f"manifest record_count must be {NOTE_COUNT}")
    if manifest.get("minimum_character_count") != MIN_NOTE_CHARS:
        issues.append(f"manifest minimum_character_count must be {MIN_NOTE_CHARS}")
    if manifest.get("maximum_character_count") != MAX_NOTE_CHARS:
        issues.append(f"manifest maximum_character_count must be {MAX_NOTE_CHARS}")
    if manifest.get("required_coverage_tags") != list(REQUIRED_COVERAGE_TAGS):
        issues.append("manifest required_coverage_tags must exactly match the contract")
    policy = manifest.get("policy", {})
    if not isinstance(policy, Mapping):
        issues.append("manifest policy must be an object")
    else:
        required_policy = {
            "evaluation_only": True,
            "frozen": True,
            "training_allowed": False,
            "threshold_tuning_allowed": False,
            "model_selection_allowed": False,
        }
        for key, expected in required_policy.items():
            if policy.get(key) is not expected:
                issues.append(f"manifest policy.{key} must be {expected}")

    _validate_public_aggregate_provenance(manifest, issues)
    records = load_stress_records(root_path)
    if len(records) != NOTE_COUNT:
        issues.append(f"dataset must contain exactly {NOTE_COUNT} records")

    record_ids = [record["id"] for record in records]
    if len(set(record_ids)) != len(record_ids):
        issues.append("record ids must be unique")
    if record_ids != sorted(record_ids):
        issues.append("records must use deterministic id ordering")

    manifest_records = manifest.get("records", [])
    manifest_by_id = {
        str(item.get("id", "")): item
        for item in manifest_records
        if isinstance(item, Mapping)
    }
    scenario_families = {
        str(item.get("scenario_family", ""))
        for item in manifest_records
        if isinstance(item, Mapping)
    }
    if len(scenario_families) != NOTE_COUNT or "" in scenario_families:
        issues.append("each record must have a distinct synthetic scenario_family")

    allowed_tags = set(REQUIRED_COVERAGE_TAGS)
    observed_tags: set[str] = set()
    observed_types: set[str] = set()
    has_combining = False
    has_variation_selector = False
    has_crlf = False
    icd_codes, rxnorm_codes = _terminology_codes()

    for record in records:
        record_id = record["id"]
        text = record["text"]
        entities = record["entities"]
        manifest_item = manifest_by_id.get(record_id, {})
        tags = tuple(record["coverage_tags"])
        if not tags:
            issues.append(f"{record_id}: coverage_tags must not be empty")
        if len(tags) != len(set(tags)):
            issues.append(f"{record_id}: coverage_tags contain duplicates")
        unknown_tags = set(tags) - allowed_tags
        if unknown_tags:
            issues.append(f"{record_id}: unknown coverage tags {sorted(unknown_tags)}")
        if list(tags) != sorted(tags, key=REQUIRED_COVERAGE_TAGS.index):
            issues.append(f"{record_id}: coverage_tags are not in contract order")
        observed_tags.update(tags)

        if not MIN_NOTE_CHARS <= len(text) <= MAX_NOTE_CHARS:
            issues.append(
                f"{record_id}: raw length {len(text)} outside "
                f"[{MIN_NOTE_CHARS}, {MAX_NOTE_CHARS}]"
            )
        if "[[" in text or "]]" in text:
            issues.append(f"{record_id}: annotation marker leaked into raw text")
        raw_bytes = Path(record["input_path"]).read_bytes()
        gold_bytes = Path(record["gold_path"]).read_bytes()
        if manifest_item.get("character_count") != len(text):
            issues.append(f"{record_id}: manifest character_count does not match raw text")
        expected_newline_style = "crlf" if "\r\n" in text else "lf"
        if manifest_item.get("newline_style") != expected_newline_style:
            issues.append(f"{record_id}: manifest newline_style does not match raw bytes")
        if manifest_item.get("raw_sha256") != hashlib.sha256(raw_bytes).hexdigest():
            issues.append(f"{record_id}: manifest raw_sha256 does not match raw bytes")
        if manifest_item.get("gold_sha256") != hashlib.sha256(gold_bytes).hexdigest():
            issues.append(f"{record_id}: manifest gold_sha256 does not match gold bytes")
        try:
            validate_file_payload(entities, raw_text=text, path=f"{record_id}.gold")
        except Exception as error:  # ValidationError details are stable and useful.
            issues.append(f"{record_id}: {type(error).__name__}: {error}")

        positions = [tuple(entity["position"]) for entity in entities]
        if positions != sorted(positions):
            issues.append(f"{record_id}: entities are not sorted by raw position")
        for entity in entities:
            entity_type = str(entity.get("type", ""))
            observed_types.add(entity_type)
            assertions = list(entity.get("assertions", []))
            canonical_assertions = [
                label for label in ASSERTION_LABELS if label in assertions
            ]
            if assertions != canonical_assertions:
                issues.append(
                    f"{record_id}: assertions are not in deterministic contract order"
                )
            candidates = list(entity.get("candidates", []))
            if candidates != sorted(candidates):
                issues.append(f"{record_id}: candidate codes are not sorted")
            allowed_codes = (
                icd_codes
                if entity_type == DIAGNOSIS
                else rxnorm_codes if entity_type == MEDICATION else set()
            )
            invalid_codes = set(candidates) - allowed_codes
            if invalid_codes:
                issues.append(
                    f"{record_id}: candidate codes absent from current terminology: "
                    f"{sorted(invalid_codes)}"
                )

        has_combining = has_combining or any(
            unicodedata.combining(character) != 0 for character in text
        )
        has_variation_selector = has_variation_selector or "\ufe0f" in text
        has_crlf = has_crlf or "\r\n" in text

    if observed_tags != allowed_tags:
        issues.append(
            "aggregate coverage tags must exactly equal the required contract: "
            f"missing={sorted(allowed_tags - observed_tags)}, "
            f"extra={sorted(observed_tags - allowed_tags)}"
        )
    if observed_types != set(OFFICIAL_ENTITY_TYPES):
        issues.append(
            "dataset must cover all five official entity types: "
            f"missing={sorted(set(OFFICIAL_ENTITY_TYPES) - observed_types)}"
        )
    if not has_combining:
        issues.append("dataset must contain a decomposed Unicode combining-mark case")
    if not has_variation_selector:
        issues.append("dataset must contain a Unicode variation-selector case")
    if not has_crlf:
        issues.append("dataset must contain a raw CRLF note")

    actual_fingerprint = stress_dataset_fingerprint(root_path)
    if manifest.get("fingerprint_sha256") != actual_fingerprint:
        issues.append("manifest fingerprint_sha256 does not match raw/gold artifacts")

    expected_distribution = stress_distribution_report(records)
    recorded_distribution = _read_json_object(root_path / "distribution.json")
    if recorded_distribution != expected_distribution:
        issues.append("distribution.json does not match the loaded corpus")

    if issues:
        raise StressDatasetError("\n".join(issues))
    return {
        "dataset_id": DATASET_ID,
        "document_count": len(records),
        "fingerprint_sha256": actual_fingerprint,
        "coverage_tags": list(REQUIRED_COVERAGE_TAGS),
        "all_official_entity_types_covered": True,
        "raw_offsets_validated": True,
        "assertion_order_validated": True,
        "candidate_terminology_validated": True,
        "unicode_combining_case": True,
        "unicode_variation_selector_case": True,
        "crlf_case": True,
        "distribution": expected_distribution,
        "public_content_copied": False,
        "input_zip_per_file_content_used": False,
    }


def stress_distribution_report(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return deterministic corpus, label, assertion, and coverage counts."""

    lengths = [len(str(record["text"])) for record in records]
    per_type = {entity_type: 0 for entity_type in OFFICIAL_ENTITY_TYPES}
    per_assertion = {label: 0 for label in ASSERTION_LABELS}
    per_candidate: dict[str, int] = {}
    per_tag = {tag: 0 for tag in REQUIRED_COVERAGE_TAGS}
    entity_count = 0
    crlf_count = combining_count = variation_count = 0

    for record in records:
        text = str(record["text"])
        crlf_count += int("\r\n" in text)
        combining_count += int(
            any(unicodedata.combining(character) != 0 for character in text)
        )
        variation_count += int("\ufe0f" in text)
        for tag in record.get("coverage_tags", []):
            per_tag[str(tag)] += 1
        for entity in record.get("entities", []):
            entity_count += 1
            per_type[str(entity["type"])] += 1
            for assertion in entity.get("assertions", []):
                per_assertion[str(assertion)] += 1
            for candidate in entity.get("candidates", []):
                code = str(candidate)
                per_candidate[code] = per_candidate.get(code, 0) + 1

    return {
        "document_count": len(records),
        "entity_count": entity_count,
        "character_lengths": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": round(statistics.fmean(lengths), 3) if lengths else 0.0,
            "median": statistics.median(lengths) if lengths else 0.0,
        },
        "entities_per_type": per_type,
        "assertions": per_assertion,
        "candidate_codes": dict(sorted(per_candidate.items())),
        "coverage_tags": per_tag,
        "robustness_cases": {
            "crlf_documents": crlf_count,
            "unicode_combining_documents": combining_count,
            "unicode_variation_selector_documents": variation_count,
        },
    }


def stress_dataset_fingerprint(
    root: str | Path = DEFAULT_STRESS_ROOT,
) -> str:
    """Hash ordered raw bytes and canonical gold bytes, independent of paths."""

    root_path = Path(root)
    manifest = _read_json_object(root_path / "manifest.json")
    digest = hashlib.sha256()
    for item in manifest.get("records", []):
        if not isinstance(item, Mapping):
            raise StressDatasetError("manifest records must be JSON objects")
        record_id = str(item.get("id", ""))
        text_bytes = (root_path / str(item.get("text_path", ""))).read_bytes()
        gold = _read_json_array(root_path / str(item.get("gold_path", "")))
        gold_bytes = _json_bytes(gold)
        for value in (record_id.encode("utf-8"), text_bytes, gold_bytes):
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
    return digest.hexdigest()


def _expected_files() -> dict[str, bytes]:
    files: dict[str, bytes] = {
        ".gitattributes": (
            b"notes/stress-004.txt -text whitespace=cr-at-eol\n"
        )
    }
    manifest_records: list[dict[str, Any]] = []
    in_memory_records: list[dict[str, Any]] = []
    digest = hashlib.sha256()

    for spec in _note_specs():
        text, entities = _compile_marked_text(spec.marked_text)
        text += "\r\n" if "crlf" in spec.features else "\n"
        text_path = f"notes/{spec.record_id}.txt"
        gold_path = f"gold/{spec.record_id}.json"
        text_bytes = text.encode("utf-8")
        gold_bytes = _json_bytes(entities)
        files[text_path] = text_bytes
        files[gold_path] = gold_bytes
        for value in (spec.record_id.encode("utf-8"), text_bytes, gold_bytes):
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
        manifest_records.append(
            {
                "id": spec.record_id,
                "scenario_family": spec.scenario_family,
                "text_path": text_path,
                "gold_path": gold_path,
                "character_count": len(text),
                "newline_style": "crlf" if "\r\n" in text else "lf",
                "coverage_tags": list(spec.coverage_tags),
                "features": list(spec.features),
                "raw_sha256": hashlib.sha256(text_bytes).hexdigest(),
                "gold_sha256": hashlib.sha256(gold_bytes).hexdigest(),
            }
        )
        in_memory_records.append(
            {
                "id": spec.record_id,
                "text": text,
                "entities": entities,
                "coverage_tags": list(spec.coverage_tags),
            }
        )

    distribution = stress_distribution_report(in_memory_records)
    files["distribution.json"] = _json_bytes(distribution)
    training_manifest = _read_json_object(TRAINING_MANIFEST)
    public_audit = training_manifest.get("public_test_audit", {})
    aggregate_profile = {
        key: public_audit[key]
        for key in PUBLIC_AGGREGATE_FIELDS
        if isinstance(public_audit, Mapping) and key in public_audit
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "created_at": "2026-07-14",
        "description": (
            "Ten frozen, independently composed synthetic Vietnamese clinical "
            "notes for evaluation and runtime stress testing only."
        ),
        "policy": {
            "evaluation_only": True,
            "frozen": True,
            "training_allowed": False,
            "threshold_tuning_allowed": False,
            "model_selection_allowed": False,
        },
        "provenance": {
            "source_name": "project-internal independently authored synthetic scenarios",
            "license": "project-internal synthetic fixture",
            "creation_method": (
                "manual scenario authoring with deterministic inline span compilation"
            ),
            "public_aggregate_source_manifest": "data/training/manifest.json",
            "public_aggregate_source_field": "public_test_audit",
            "public_aggregate_profile": aggregate_profile,
            "public_content_copied": False,
            "public_per_file_text_accessed": False,
            "public_per_file_output_accessed": False,
            "input_zip_used_for_labels": False,
            "note": (
                "Only aggregate length/structure counts previously recorded in the "
                "training manifest informed the broad profile; no organizer text, "
                "prediction, label, or per-file statistic was copied."
            ),
        },
        "terminology_root": "data/terminology/minimal",
        "required_coverage_tags": list(REQUIRED_COVERAGE_TAGS),
        "record_count": NOTE_COUNT,
        "minimum_character_count": MIN_NOTE_CHARS,
        "maximum_character_count": MAX_NOTE_CHARS,
        "fingerprint_sha256": digest.hexdigest(),
        "records": manifest_records,
    }
    files["manifest.json"] = _json_bytes(manifest)
    return files


def _compile_marked_text(marked_text: str) -> tuple[str, list[dict[str, Any]]]:
    raw_parts: list[str] = []
    entities: list[dict[str, Any]] = []
    cursor = 0
    raw_length = 0
    while cursor < len(marked_text):
        marker_start = marked_text.find("[[", cursor)
        if marker_start < 0:
            suffix = marked_text[cursor:]
            raw_parts.append(suffix)
            raw_length += len(suffix)
            break
        prefix = marked_text[cursor:marker_start]
        raw_parts.append(prefix)
        raw_length += len(prefix)
        marker_end = marked_text.find("]]", marker_start + 2)
        if marker_end < 0:
            raise StressDatasetError("unterminated annotation marker")
        fields = marked_text[marker_start + 2 : marker_end].split("|", 3)
        if len(fields) != 4:
            raise StressDatasetError("annotation marker must contain four fields")
        entity_type, assertion_field, candidate_field, surface = fields
        assertions = [] if assertion_field == "-" else assertion_field.split(",")
        candidates = [] if candidate_field == "-" else candidate_field.split(",")
        start = raw_length
        raw_parts.append(surface)
        raw_length += len(surface)
        entities.append(
            {
                "text": surface,
                "position": [start, raw_length],
                "type": entity_type,
                "assertions": assertions,
                "candidates": candidates,
            }
        )
        cursor = marker_end + 2
    return "".join(raw_parts), entities


def _validate_public_aggregate_provenance(
    manifest: Mapping[str, Any], issues: list[str]
) -> None:
    provenance = manifest.get("provenance", {})
    if not isinstance(provenance, Mapping):
        issues.append("manifest provenance must be an object")
        return
    for flag in (
        "public_content_copied",
        "public_per_file_text_accessed",
        "public_per_file_output_accessed",
        "input_zip_used_for_labels",
    ):
        if provenance.get(flag) is not False:
            issues.append(f"manifest provenance.{flag} must be false")
    if provenance.get("public_aggregate_source_manifest") != "data/training/manifest.json":
        issues.append("public aggregate source must be data/training/manifest.json")
    if provenance.get("public_aggregate_source_field") != "public_test_audit":
        issues.append("public aggregate source field must be public_test_audit")

    training_manifest = _read_json_object(TRAINING_MANIFEST)
    source = training_manifest.get("public_test_audit", {})
    expected = {
        key: source[key]
        for key in PUBLIC_AGGREGATE_FIELDS
        if isinstance(source, Mapping) and key in source
    }
    actual = provenance.get("public_aggregate_profile")
    if actual != expected:
        issues.append("public aggregate profile drifted from data/training/manifest.json")
    if isinstance(actual, Mapping) and set(actual) != set(PUBLIC_AGGREGATE_FIELDS):
        issues.append("public aggregate profile contains missing or non-aggregate fields")


def _terminology_codes() -> tuple[set[str], set[str]]:
    return (
        _read_tsv_codes(TERMINOLOGY_ROOT / "icd10_terms.tsv"),
        _read_tsv_codes(TERMINOLOGY_ROOT / "rxnorm_terms.tsv"),
    )


def _read_tsv_codes(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            str(row["code"])
            for row in csv.DictReader(handle, delimiter="\t")
            if row.get("code")
        }


def _check_expected_files(root: Path, expected: Mapping[str, bytes]) -> None:
    expected_paths = set(expected)
    actual_paths = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file()
    } if root.exists() else set()
    missing = sorted(expected_paths - actual_paths)
    extra = sorted(actual_paths - expected_paths)
    changed = sorted(
        relative_path
        for relative_path in expected_paths & actual_paths
        if (root / relative_path).read_bytes() != expected[relative_path]
    )
    if missing or extra or changed:
        raise StressDatasetError(
            "frozen dataset drift: "
            f"missing={missing}, extra={extra}, changed={changed}"
        )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise StressDatasetError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(payload, dict):
        raise StressDatasetError(f"{path}: expected a JSON object")
    return payload


def _read_json_array(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise StressDatasetError(f"cannot read JSON array {path}: {error}") from error
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise StressDatasetError(f"{path}: expected a JSON array of objects")
    return payload


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


__all__ = [
    "DATASET_ID",
    "DEFAULT_STRESS_ROOT",
    "REQUIRED_COVERAGE_TAGS",
    "StressDatasetError",
    "build_stress_dataset",
    "load_stress_records",
    "stress_dataset_fingerprint",
    "stress_distribution_report",
    "validate_stress_dataset",
]
