import re
with open(f"../chatbot_ai_user_and_history/user_and_history/Phuc/123.txt", "r", encoding="utf-8") as f:
    content = f.read()
chat_history = re.split(r'(?i)(?=\b(?:user|bot):)', content, flags=re.MULTILINE)
chat_history = [item.strip() for item in chat_history if item.strip()]
print(chat_history)
# for text in chat_history[-10:]: