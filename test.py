from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import re

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

model_name = "MoritzLaurer/bge-m3-zeroshot-v2.0-c"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.model_max_length = 8192
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

premise = """Triệu chứng viêm đường hô hấp dưới thường thể hiện qua:  
Triệu chứng liên quan đến khí quản: khàn giọng, khó nói.
Triệu chứng liên quan đến phế quản: ho khan, ho kèm theo đờm, nặng tức ngực.
Triệu chứng liên quan đến tiểu phế quản: khó thở, thở khò khè, thở rít.
Triệu chứng tổn thương phổi: khó thở, đau ngực khi hít sâu, ho khạc đờm, ho ra máu.  
Triệu chứng viêm đường hô hấp dưới cụ thể với từng loại bệnh:
Triệu chứng viêm phế quản cấp tính
Giai đoạn ủ bệnh: Sau khi tiếp xúc với virus, người bệnh sẽ có thời gian từ một đến ba ngày ủ bệnh và không có triệu chứng gì trong thời gian này.
Giai đoạn viêm long đường hô hấp trên: trong giai đoạn này, bệnh nhân có các triệu chứng của viêm đường hô hấp trên như:  
Hắt hơi.  
Sổ mũi.  
Đau họng.  
Sốt nhẹ.  
Mệt mỏi, đau nhức cơ, khớp.  
Giai đoạn viêm phế quản cấp: Bệnh nhân sẽ có các triệu chứng sau:  
Ban đầu là ho khan, sau đó ho kèm theo đờm (đờm có thể có màu trắng, vàng, đục hoặc đôi khi kèm theo máu ).  
Đau rát xương ức khi ho.  
Triệu chứng viêm phế quản mãn tính
Triệu chứng thay đổi khác nhau tùy giai đoạn:  
Giai đoạn mới bắt đầu triệu chứng xuất hiện là ho và khạc ra đờm. Ho xảy ra từng đợt, nhiều lần trong năm, đặc biệt khi trời lạnh hoặc thời tiết thay đổi, có thể ho khan hoặc ho kèm đờm có màu trắng và bọt. Khi tình trạng ho kéo dài nhiều ngày, đờm sẽ đặc hơn, có màu vàng và mủ.
Giai đoạn muộn hơn bệnh nhân sẽ cảm thấy khó thở, nặng nề như bị đè nén trong lồng ngực.
Ngoài ra còn một số triệu chứng không thường xuyên khác có thể kể đến như sút cân, da dẻ xanh xao, tim đập nhanh.  
Triệu chứng viêm phổi
Tuỳ vào tác nhân gây bệnh mà triệu chứng và tiến triển của bệnh có thể thay đổi khác nhau đôi chút.
Viêm phổi do tác nhân vi khuẩn điển hình: bệnh nhân có triệu chứng:  
Rét run.  
Sốt cao trên 39ºC, kèm theo ho khạc đờm và đau tức màng phổi.  
Khó thở.  
Nhịp thở nhanh trên 30 lần/phút.  
Có thể xuất hiện những mụn nước ở môi.  
Viêm phổi do tác nhân vi khuẩn không điển hình hoặc virus: Đa phần xảy ra ở trẻ em và người lớn tuổi, với những triệu chứng âm thầm hơn:  
Sốt nhẹ.  
Nhức đầu.  
Ho khan."""

hypothesis = """Khó thở, ho khan, căng lồng ngực là các triệu chứng thường gặp trong viêm đường hô hấp dưới, cụ thể có thể liên quan đến viêm phế quản hoặc viêm phổi.

- Trong viêm phế quản cấp: có thể xuất hiện ho khan, ho kèm đờm, đau rát xương ức khi ho.  
- Trong viêm phổi (đặc biệt do vi khuẩn): có thể xuất hiện khó thở, sốt cao, đau tức màng phổi, nhịp thở nhanh.  
- Trong viêm phế quản mãn tính: có thể có triệu chứng nặng hơn như khó thở, cảm giác bị đè nén trong lồng ngực, đặc biệt khi thời tiết thay đổi.

Tuy nhiên, các triệu chứng này có thể xuất hiện ở nhiều bệnh lý khác nhau và cần được chẩn đoán chính xác bởi bác sĩ qua khám lâm sàng và các xét nghiệm phù hợp.

👉 Bạn nên đến các cơ sở y tế hoặc gặp bác sĩ để được thăm khám trực tiếp, vì đây chỉ là thông tin tham khảo từ hệ thống."""

split = [s.strip() for s in re.split(r"[.!]", hypothesis) if s.strip()]

llm = ChatOllama(
    model="qwen3:4b-instruct",
    num_ctx=4096,
    num_predict=2048,
    temperature=0,
    reasoning = False,
    keep_alive='30m'
)

def prompt_chat(x, y):
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(x),
        HumanMessagePromptTemplate.from_template(y)
    ])
    return prompt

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
    "Văn bản cần tách: \n{premise}"
)

chain = (
    prompt_chat(system_instruction, human_instruction)
    | llm
    | StrOutputParser()
)
sentences = chain.invoke({"premise" : premise})
data = json.loads(sentences)

for h in split:
    for p in data.get("ideas", ""):
        input = tokenizer(p.strip(), h.strip(), truncation=True, return_tensors="pt", max_length=2048)
        output = model(input["input_ids"].to(device))
        prediction = torch.softmax(output["logits"][0], -1).tolist()
        label_names = ["entailment", "not_entailment"]
        prediction = {name: round(float(pred) * 100, 1) for pred, name in zip(prediction, label_names)}
        print('Premise:' + p.strip())
        print('Hypothesis:' + h.strip())
        print(prediction)