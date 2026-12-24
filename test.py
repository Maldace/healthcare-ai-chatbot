import os
path = '../chatbot_ai_user_and_history/user_and_history/Phuc/123.txt'

# Check whether the specified path is
# an existing file
isFile = os.path.isfile(path)
print(isFile)