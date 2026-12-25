# Imports here
import logging
import os
import re
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv

import pyodbc
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
)
from flask_socketio import SocketIO, emit, join_room, leave_room
from gtts import gTTS
from werkzeug.middleware.proxy_fix import ProxyFix

import chatbot

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Config:
    """Application configuration with secure defaults"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or os.urandom(24)
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() in ('true', '1', 't')
    CORS_ORIGINS = os.environ.get('CORS_ORIGINS', '*')

load_dotenv()
DRIVER_NAME = os.getenv("DRIVER_NAME")
SERVER_NAME = os.getenv("SERVER_NAME")
DATABASE_NAME = os.getenv("DATABASE_NAME")
connection_string = f'DRIVER={DRIVER_NAME};SERVER={SERVER_NAME};DATABASE={DATABASE_NAME};Trusted_Connection=yes;'
conn = pyodbc.connect(connection_string)


app = Flask(__name__)
app.config.from_object(Config)
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=7)
app.secret_key = os.getenv("MY_SECRET_KEY")

app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

socketio = SocketIO(
    app,
    cors_allowed_origins=app.config['CORS_ORIGINS'],
    logger=True,
    engineio_logger=True,
    async_mode="threading"
)

active_users: dict[str, dict] = {}

def get_rooms(user):

    rooms = []

    # for (root, dirs, file) in os.walk(f'../chatbot_ai_user_and_history/user_and_history/{user}'):
    #         for f in file:
    for path, subdirs, files in os.walk(f'../chatbot_ai_user_and_history/user_and_history/{user}'):
        for name in sorted(files, key=lambda name: os.path.getmtime(os.path.join(path, name)), reverse=True):
            if '.txt' in name:
                rooms.append(name.replace('.txt', ''))

    return rooms
    

@app.route("/health")
def health():
    return {"status": "ok"}, 200

@app.route('/')
def index():
    try:
        if 'username' not in session:
            return render_template('login.html')
        
        return render_template(
            'index.html',
            username = session['username'],
            rooms = get_rooms(session['username'])
        )
    except Exception as e:
        logger.error(f"Redirect index error: {e!s}")
        return render_template('login.html', error='Có lỗi, vui lòng đăng nhập lại!')

# @app.route('/login')
# def loginRedirect():
#     return render_template(
#         'login.html'
#     )
    
@app.route('/login', methods = ['GET', 'POST'])
def login():
    try:
        if request.method == 'POST':
            typed_username = request.form['username']
            cursor = conn.cursor()
            sql = "select password from tblUser where username like ?"
            cursor.execute(sql, (typed_username,))
            real_password = cursor.fetchone()
            cursor.close()
            if real_password==None:
                flash('Tài khoản hoặc mật khẩu không đúng. Vui lòng thử lại!')
            else:
                typed_password = request.form['password']
                if typed_password==real_password[0]:
                    session['username'] = request.form['username']
                    session.permanent = True
                    return redirect('/')
                else:
                    flash('Tài khoản hoặc mật khẩu không đúng. Vui lòng thử lại!')
            return render_template('login.html')
    except Exception as e:
        logger.error(f"Login error: {e!s}")
        return render_template('login.html', error='Có lỗi, vui lòng đăng nhập lại!')

@app.route('/logout')
def logout():
    try:
        session.pop('username', None)
        return redirect('/')
    except Exception as e:
        logger.error(f"Logout error: {e!s}")
        return render_template('login.html', error='Có lỗi, vui lòng đăng nhập lại!')

@app.route('/register_redirect')
def register_redirect():
    try:
        return render_template('register.html')
    except Exception as e:
        logger.error(f"Redirect register error: {e!s}")
        return render_template('login.html', error='Có lỗi, vui lòng đăng nhập lại!')

@app.route('/register', methods = ['GET', 'POST'])
def register():
    try:
        if request.method == 'POST':
            if request.form['password'] == request.form['confirmPassword']:
                username = request.form['username']
                password = request.form['password']
                email = request.form['email']
                phone = request.form['phone']
                sql = "select username from tblUser where username like ?"
                cursor = conn.cursor()
                cursor.execute(sql, (username,))
                existing_user = cursor.fetchone()
                if existing_user == None:
                    sql = 'insert into tblUser (username, password, email, phone) values (?, ?, ?, ?)'
                    cursor.execute(sql, (username, password, email, phone))
                    conn.commit()
                    os.mkdir(f'../chatbot_ai_user_and_history/user_and_history/{username}')
                    with open(f"../chatbot_ai_user_and_history/user_and_history/{username}/General.txt", "x", encoding="utf-8"):
                        pass
                    general="""User:Welcome to the Healthcare Chatbot AI!
Bot:Here you can ask the chatbot about symptoms, medicine, diet,... of some diseases.
User:Be careful, as the information given by chatbot can be miscorrect and is just for reference only, cannot replace doctor's instruction.
Bot:So, enjoy!!
                    """
                    with open(f"../chatbot_ai_user_and_history/user_and_history/{username}/General.txt", "a", encoding="utf-8") as f:
                        f.write(general)
                    flash('Đăng ký tài khoản thành công. Vui lòng đăng nhập để sử dụng dịch vụ.')
                    return redirect('/')
                else:
                    flash('Tên tài khoản đã được sử dụng. Vui lòng chọn tên khác.')
            else:
                flash('Mật khẩu nhập lại không đúng. Vui lòng thử lại!')
            return render_template('register.html')
    except Exception as e:
        logger.error(f"Register error: {e!s}")
        return render_template('login.html', error='Có lỗi, vui lòng đăng nhập lại!')
    finally:
        cursor.close()

@socketio.event
def connect():
    try:
        if 'username' not in session:
            session['username'] = 'User'
        
        active_users[request.sid] = {
            'username': session['username'],
            'connected_at': datetime.now().isoformat()
        }
        
        
        logger.info(f"User connected: {session['username']}")
    
    except Exception as e:
        logger.error(f"Connection error: {e!s}")
        return False

@socketio.event
def disconnect():
    try:
        if request.sid in active_users:
            username = active_users[request.sid]['username']
            del active_users[request.sid]
            
            # emit('active_users', {
            #     'users': [user['username'] for user in active_users.values()]
            # }, broadcast=True)
            
            logger.info(f"User disconnected: {username}")
    
    except Exception as e:
        logger.error(f"Disconnection error: {e!s}")

@socketio.on('join')
def on_join(data: dict):
    try:
        username = session['username']
        room = data['room']

        if room not in get_rooms(username):
            logger.warning(f"Invalid room join attempt: {room}")
            return
        
        join_room(room)
        active_users[request.sid]['room'] = room
        
        with open(f"../chatbot_ai_user_and_history/user_and_history/{username}/{room}.txt", "r", encoding="utf-8") as f:
            content = f.read()
        chat = re.split(r'(?i)(?=\b(?:user|bot):)', content, flags=re.MULTILINE)
        chat = [item.strip() for item in chat if item.strip()]
        for text in chat:
            sender, msg = text.split(':', 1)
            if sender==('Bot'):
                emit('message', {
                    'msg': msg,
                    'username': username,
                    'room': room,
                    'sender': 'Bot',
                    'timestamp': datetime.now().isoformat()
                }, room=room)
            else:
                emit('message', {
                    'msg': msg,
                    'username': username,
                    'room': room,
                    'sender': username,
                    'timestamp': datetime.now().isoformat()
                }, room=room)
        
        logger.info(f"User {username} joined room: {room}")
    
    except Exception as e:
        logger.error(f"Join room error: {e!s}")

@socketio.on('leave')
def on_leave(data: dict):
    try:
        username = session['username']
        room = data['room']
        
        leave_room(room)
        if request.sid in active_users:
            active_users[request.sid].pop('room', None)
        
        # emit('status', {
        #     'msg': f'{username} has left the room.',
        #     'type': 'leave',
        #     'timestamp': datetime.now().isoformat()
        # }, room=room)
        
        logger.info(f"User {username} left room: {room}")
    
    except Exception as e:
        logger.error(f"Leave room error: {e!s}")

@socketio.on('message')
def handle_message(data: dict):
    try:
        start = time.perf_counter()
        username = session['username']
        room = data.get('room', 'General')
        message = data.get('msg', '').strip()
        
        if not message:
            return
        
        timestamp = datetime.now().isoformat()

        if room != 'General':
            emit('message', {
                    'msg': message,
                    'username': username,
                    'room': room,
                    'sender': username,
                    'timestamp': timestamp
                }, room=room)
                    
            bot_answer = chatbot.chat(message, room, username)
            emit('message', {
                    'msg': bot_answer,
                    'username': 'Bot',
                    'room': room,
                    'sender': 'Bot',
                    'timestamp': timestamp
                }, room=room)
            
            with open(f"../chatbot_ai_user_and_history/user_and_history/{username}/{room}.txt", "a", encoding="utf-8") as f:
                f.write(f'User:{message}\n')

            with open(f"../chatbot_ai_user_and_history/user_and_history/{username}/{room}.txt", "a", encoding="utf-8") as f:
                f.write(f'Bot:{bot_answer}\n')    
            
            logger.info(f"Message sent in {room} by {username}")
            print(f"Get message: {time.perf_counter() - start:.2f}s") 
    
    except Exception as e:
        logger.error(f"Message handling error: {e!s}")
        
@socketio.on('createAudio')
def create_audio(data):
    try:
        message = data['msg']
        user = data['user']
        tts = gTTS(text=message, lang='vi')
        if not os.path.exists(f'static/{user}'):
            os.makedirs(f'static/{user}')
        filepath = f"static/{user}/readMessage.mp3"
        # print(filepath)
        tts.save(filepath)
        emit('readMessage',{
            'filepath': filepath
        })
    except Exception as e:
        logger.error(f"Message reading error: {e!s}")
        
# @app.route('/audio/<user>/<filename>', methods = ['POST'])
# def createAudio(user, filename):
#     try:
#         message = request.form.get('mess')
#         tts = gTTS(text=message, lang='vi')
#         filepath = f"../chatbot_ai_user_and_history/user_and_history/{user}/readMessage.mp3"
#         # filepath = 'D:/chatbot_ai_user_and_history/user_and_history/Minh'
#         tts.save(filepath)
#         # folder = os.path.abspath()
#     except Exception as e:
#         logger.error(f"Message reading error: {str(e)}")

@socketio.on('create_new_chat')
def create_chat(data):
    try:
        room = data['roomName']
        username = session['username']
        path = f'../chatbot_ai_user_and_history/user_and_history/{username}/{room}.txt'
        if os.path.isfile(path):
            emit("deny_create_chat", {})
            return
        
        emit(
            "new_chat",
            {
                "room": room
            },
            broadcast=True
        )
    except Exception as e:
        logger.error(f"Create chat error: {e!s}")

@socketio.on('edit-name')
def edit_room_name(data):
    try:
        room = data['room']
        new_name = data['newName']
        username = session['username']
        os.rename(f"../chatbot_ai_user_and_history/user_and_history/{username}/{room}.txt",f"../chatbot_ai_user_and_history/user_and_history/{username}/{new_name}.txt")
    except Exception as e:
        logger.error(f"Edit room name error: {e!s}")

@socketio.on('delete')
def delete_room(data):
    try:
        room = data['room']
        username = session['username']
        os.remove(f"../chatbot_ai_user_and_history/user_and_history/{username}/{room}.txt")
    except Exception as e:
        logger.error(f"Delete room error: {e!s}")

# if __name__ == '__main__':
#     port = int(os.environ.get('PORT', 5000))
#     socketio.run(
#         app,
#         host='0.0.0.0',
#         port=port,
#         debug=app.config['DEBUG'],
#         use_reloader=app.config['DEBUG']
# )
if __name__ == "__main__":
    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=False,
        allow_unsafe_werkzeug=True 
    )