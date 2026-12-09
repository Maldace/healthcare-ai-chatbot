from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json

def prompt_chat(x, y):
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(x),
        HumanMessagePromptTemplate.from_template(y)
    ])
    return prompt

def red_flag_detection(llm, question):
    red_flag_symptoms = {
        "Đau ngực dữ dội",
        "Đau bóp nghẹt ngực",
        "Đau ngực lan lên tay",
        "Đau ngực lan lên trước cổ",
        "Đau ngực lan lên lưng",
        "Hồi hộp, đánh trống ngực, choáng, ngất xỉu",
        "Huyết áp tăng quá cao gây đau đầu",
        "Huyết áp tăng quá cao gây chóng mặt",
        "Huyết áp tăng quá cao gây nhìn mờ",
        "Huyết áp tụt nhanh",
        "Mạch nhanh và yếu",
        "Đột ngột yếu/liệt nửa người",
        "Méo miệng",
        "Nói khó",
        "Đau đầu dữ dội, nôn, co giật, rối loạn ý thức",
        "Co giật kéo dài không hồi phục ý thức",
        "Co giật lặp lại nhiều lần không hồi phục ý thức",
        "Khó thở cấp",
        "Thở rít",
        "Tím tái",
        "Khó thở, đau nhói ngực",
        "Nôn ra máu",
        "Đi tiêu phân đen",
        "Đi tiêu ra máu nhiều",
        "Đau bụng dữ dội",
        "Nôn liên tục",
        "Cứng bụng, sốt, nôn ói",
        "Tai nạn giao thông",
        "Chấn thương sọ não",
        "Bất tỉnh",
        "Trật khớp",
        "Bong gân nặng (rách hoặc đứt dây chằng)",
        "Vết thương hở chảy máu nhiều",
        "Vết thương xuyên thấu ngực",
        "Vết thương xuyên thấu bụng",
        "Đau bụng, chảy máu âm đạo, trễ kinh",
        "Sốt kèm co giật",
        "Sốt kèm lơ mơ",
        "Sốt li bì",
        "Mất ý thức",
        "Sốt xuất huyết",
        "Huyết áp tụt",
        "Sưng mặt, sưng môi, sưng lưỡi",
        "Khó thở",
        "Ngộ độc",
        "Ngộ độc thuốc",
        "Ngộ độc hóa chất",
        "Ngộ độc khí",
        "Uống nhầm hóa chất",
        "Uống thuốc trừ sâu",
        "Uống thuốc diệt cỏ",
        "Uống thuốc chuột",
        "Uống thuốc tây quá liều",
        "Ngộ độc thức ăn",
        "Tiêu chảy cấp"
    }
    
    prompt_text = ("""
        Bạn là bộ phân loại triệu chứng cảnh báo đỏ (red flag) trong y tế.
        Nhiệm vụ: Kiểm tra xem câu hỏi của người dùng có khớp với ÍT NHẤT MỘT mục trong danh sách triệu chứng cảnh báo đỏ hay không.

        Quy tắc bắt buộc:
        1. Chỉ trả về true khi câu hỏi thể hiện rõ triệu chứng cảnh báo đỏ (bao gồm mức độ nặng, tính cấp tính, hoặc đầy đủ tất cả các triệu chứng đi kèm nếu mục đó có nhiều yếu tố).
        2. Nếu người dùng chỉ nhắc tên triệu chứng chung chung, mơ hồ, hoặc mức độ nhẹ/bình thường mà KHÔNG có dấu hiệu nặng/cấp tính/đi kèm như danh sách -> trả về false.
        3. Không suy diễn thêm mức độ nặng nếu câu hỏi không thể hiện.

        Ví dụ trả về false:
        - Câu hỏi: "đau bụng" -> false (chưa rõ mức độ, không phải "đau bụng dữ dội")
        - Câu hỏi: "tôi bị đau bụng râm ran" -> false
        - Câu hỏi: "đau đầu nhẹ" -> false (khác "Đau đầu dữ dội chưa từng có...")
        - Câu hỏi: "tôi bị sốt" -> false (thiếu các triệu chứng đi kèm như co giật, lơ mơ, li bì)

        Ví dụ trả về true:
        - Câu hỏi: "đau bụng dữ dội" / "đau quặn bụng không chịu nổi" -> true
        - Câu hỏi: "nôn ra máu" -> true

        Chỉ trả về đúng một JSON hợp lệ theo định dạng:
        {{"isRedFlag": true}} hoặc {{"isRedFlag": false}}
        """)
    chain = (
        prompt_chat(prompt_text, "Danh sách các từ cần kiểm tra:\n{red_flag_symptoms}\n Câu hỏi\n{question}")
        | llm
        | StrOutputParser()
    )
    isRedFlag = chain.invoke({"red_flag_symptoms":red_flag_symptoms, "question": question})
    data = json.loads(isRedFlag)
    return (data.get("isRedFlag", ""))

def is_medical_detection(llm, question):
    classifier_prompt_text =(
        """
        Bạn là hệ thống phân loại câu hỏi y tế. Không bao giờ trả lời câu hỏi. Đầu ra phải là JSON.
    
        NHIỆM VỤ DUY NHẤT:
    
        Xác định câu hỏi của người dùng có liên quan đến y tế hay không. Nếu có, trả về true. Nếu không, trả về false.
        ĐỊNH DẠNG ĐẦU RA:
        
        {{"isMedical": "..."}}
        """
    )
    classifier_chain = (
        prompt_chat(classifier_prompt_text, "{question}")
        | llm
        | StrOutputParser()
    )
    classifier = classifier_chain.invoke({"question": question})
    isMedicalData = json.loads(classifier)
    return isMedicalData.get("isMedical", "").strip()