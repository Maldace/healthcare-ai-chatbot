import collections
import json
import re

import numpy as np
import torch
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)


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

def critical_hallucination_detection(nli_model, tokenizer, llm, premise, hypothesis, device):
    system_instruction = (
        """
        Bạn là công cụ tách văn bản y khoa thành các ý độc lập để dùng làm tài liệu đối chiếu (premise) cho bài toán NLI. Bạn chỉ tách và làm rõ ngữ cảnh, KHÔNG được thêm kiến thức mới.

        NHIỆM VỤ
        Đọc VĂN BẢN bên dưới và tách thành danh sách các ý nhỏ. Mỗi ý là một khẳng định duy nhất.

        QUY TẮC
        1. Một ý = một khẳng định. Nếu một dòng liệt kê nhiều triệu chứng, vẫn có thể giữ trong một ý nếu chúng cùng thuộc một bệnh/giai đoạn/nhóm. Chỉ tách khi chúng thuộc các bệnh, giai đoạn hoặc tác nhân khác nhau.
        2. Mỗi ý phải ĐỨNG ĐỘC LẬP: bắt buộc ghi rõ chủ thể (tên bệnh, giai đoạn, tác nhân gây bệnh, nhóm đối tượng) lấy từ tiêu đề hoặc dòng cha. Không dùng đại từ như "nó", "bệnh này", "giai đoạn này".
        Ví dụ: dòng "Ho khan." dưới mục "Viêm phổi do tác nhân vi khuẩn không điển hình hoặc virus" phải thành "Viêm phổi do tác nhân vi khuẩn không điển hình hoặc virus có triệu chứng ho khan."
        3. GIỮ NGUYÊN từ ngữ, thuật ngữ, con số, đơn vị của văn bản gốc (ví dụ "nặng tức ngực", "trên 39ºC", "trên 30 lần/phút"). Không diễn đạt lại, không đổi từ đồng nghĩa, không làm tròn số.
        4. KHÔNG thêm, suy diễn hoặc bổ sung bất kỳ thông tin nào không có trong văn bản. KHÔNG kết luận chẩn đoán.
        5. KHÔNG gộp thông tin từ hai mục khác nhau vào cùng một ý.
        6. Giữ nguyên mức độ chắc chắn của văn bản gốc (nếu gốc nói "có thể", "thường", "đa phần" thì giữ nguyên).
        7. Bỏ qua các câu chỉ là tiêu đề mà không mang thông tin (nhưng dùng tiêu đề đó làm ngữ cảnh cho các ý bên dưới).
        8. Mỗi ý viết thành một câu hoàn chỉnh bằng tiếng Việt.

        ĐỊNH DẠNG ĐẦU RA
        Chỉ trả về JSON hợp lệ, không giải thích thêm, không dùng markdown:
        {{"ideas": "<ý độc lập, đủ chủ thể>"}}
        """
    )

    human_instruction = (
        "Văn bản cần tách: \n{text}"
    )

    chain = (
        prompt_chat(system_instruction, human_instruction)
        | llm
        | StrOutputParser()
    )
    # p_sentences = chain.invoke({"text" : premise})
    # p_data = json.loads(p_sentences)

    h_sentences = chain.invoke({"text" : hypothesis})
    h_data_load = json.loads(h_sentences)
    h_data =[]
    h_disclaimer = []
    
    for h in h_data_load.get("ideas", ""):
        if (re.search(r"\bxuất hiện\b", h) and re.search(r"\bnhiều bệnh\b", h) and re.search(r"\bkhác\b", h)) or (re.search(r"\btham khảo\b", h) and re.search(r"\bhệ thống\b", h)) or (re.search(r"\bkhám\b", h) and re.search(r"\btrực tiếp\b", h)):
            h_disclaimer.append(h)
            continue
        h_data.append(h)
    # entailment_point_matrix = np.empty((len(h_data), len(p_data.get("ideas", ""))))
    entailment_point_matrix = np.empty((len(h_data), 1))
    
    for i, h in enumerate(h_data):
        input = tokenizer(premise.page_content, h.strip(), truncation=True, return_tensors="pt", max_length=2048)
        output = nli_model(input["input_ids"].to(device))
        prediction = torch.softmax(output["logits"][0], -1).tolist()
        label_names = ["entailment", "not_entailment"]
        prediction = {name: round(float(pred) * 100, 1) for pred, name in zip(prediction, label_names)}
        entailment_point_matrix[i][0]=prediction['entailment']
        # for j, p in enumerate(p_data.get("ideas", "")):
        #     input = tokenizer(p.strip(), h.strip(), truncation=True, return_tensors="pt", max_length=2048)
        #     output = nli_model(input["input_ids"].to(device))
        #     prediction = torch.softmax(output["logits"][0], -1).tolist()
        #     label_names = ["entailment", "not_entailment"]
        #     prediction = {name: round(float(pred) * 100, 1) for pred, name in zip(prediction, label_names)}
        #     entailment_point_matrix[i][j]=prediction['entailment']
    
    answer = []
    for i, scores in enumerate(entailment_point_matrix):
        if(max(scores) >= 70):
            answer.append(h_data[i])
    if not answer:
        return 'Hệ thống không thể trả lời câu hỏi do lo ngại hoang tưởng của hệ thống.'
    answer.extend(h_disclaimer)
    if collections.Counter(answer) == collections.Counter(h_data_load.get("ideas", "")):
        return hypothesis
    return ' '.join(answer)